"""
python -u 05_gemm_benchmark.py 2>&1 | tee gemm_benchmark.log

ncu --kernel-name 'regex:gemm_kernel' --launch-count 1 --section LaunchStats --section Occupancy --section MemoryWorkloadAnalysis --section SchedulerStats --export gemm_baseline_ncu python 05_gemm_benchmark.py --profile baseline

ncu --kernel-name 'regex:gemm_kernel' --launch-count 1 --section LaunchStats --section Occupancy --section MemoryWorkloadAnalysis --section SchedulerStats --export gemm_cached_ncu python 05_gemm_benchmark.py --profile cached
"""
import argparse
import contextlib
import ctypes as ct
import importlib
import io

import numpy as np
import tvm
from cuda.bindings import runtime as cu

# 文件名以数字开头，不能直接用普通的 from ... import 语法。
gpu = importlib.import_module("03_gemm_gpu")


def check_cuda(ret):
    status, *values = ret # ret 是一个元组
    if int(status) != 0: # 0 代表正确，非零抛出错误
        raise RuntimeError(f"CUDA error: {status}")
    return values[0] if len(values) == 1 else None


def benchmark(fn, stream, number=100, repeat=5):
    # 预热，让模块加载、首次调用等初始化开销不进入正式测量
    for _ in range(10): fn()
    check_cuda(cu.cudaStreamSynchronize(stream)) # 强制 CPU 阻塞等待

    # 创建秒表
    start = check_cuda(cu.cudaEventCreate())
    stop = check_cuda(cu.cudaEventCreate())
    samples = []
    try:
        for _ in range(repeat):
            check_cuda(cu.cudaEventRecord(start, stream))
            for _ in range(number):
                fn()
            check_cuda(cu.cudaEventRecord(stop, stream))
            # 让 CPU 在这里停下来死等，直到 GPU 执行到 stop 标记（即 100 次计算全部完成）
            check_cuda(cu.cudaEventSynchronize(stop)) # 如果漏掉这句，下面读时间时 GPU 可能还没算完，会直接报错
            total_ms = check_cuda(cu.cudaEventElapsedTime(start, stop))
            samples.append(total_ms * 1000 / number)  # ms 转 μs，再求单次平均
    finally:
        check_cuda(cu.cudaEventDestroy(start))
        check_cuda(cu.cudaEventDestroy(stop))

    return samples

class Cublas:
    def __init__(self, stream):
        self.lib = ct.CDLL("/usr/local/cuda/lib64/libcublas.so.12")
        self.handle = ct.c_void_p()

        # ctypes 告诉 Python C 函数参数和返回类型，避免指针被错误截断
        p, i, f = ct.c_void_p, ct.c_int, ct.POINTER(ct.c_float)
        signatures = {
            "cublasCreate_v2": [ct.POINTER(p)],
            "cublasDestroy_v2": [p],
            "cublasSetStream_v2": [p, p],
            "cublasSetMathMode": [p, i],
            "cublasSgemm_v2": [
                p, i, i, i, i, i, f, p, i, p, i, f, p, i
            ],
        }
        for name, args in signatures.items():
            fn = getattr(self.lib, name)
            fn.argtypes = args
            fn.restype = i

        self.check(self.lib.cublasCreate_v2(ct.byref(self.handle)))
        self.check(self.lib.cublasSetStream_v2(self.handle, stream))
        # CUDA 12.8 头文件中 CUBLAS_PEDANTIC_MATH = 2，采用 FP32 而不是 TF32
        self.check(self.lib.cublasSetMathMode(self.handle, 2))
        self.alpha, self.beta = ct.c_float(1), ct.c_float(0) # C = alpha * (A * B) + beta * C，设置 alpha = 1，beta = 0

    @staticmethod
    def check(code):
        if code != 0:
            raise RuntimeError(f"cuBLAS status: {code}")

    def gemm(self, a, b, c, m, n, k):
        # cuBLAS 默认列优先，所以传入 C^T = B^T @ A^T，它与 C = A @ B 等价
        self.check(self.lib.cublasSgemm_v2(
            self.handle, 0, 0, n, m, k, # 这里的 0 代表不转置 A 和 B
            ct.byref(self.alpha), b.data_ptr(), n, a.data_ptr(), k, # [N, K] * [K, M]
            ct.byref(self.beta), c.data_ptr(), n, # [N, M]
        ))

    def close(self):
        self.check(self.lib.cublasDestroy_v2(self.handle)) # 用完后销毁 cuBLAS 句柄，释放底层占用的显存工作区和驱动资源


SCHEDULES = {
    "baseline": gpu.schedule_gpu,
    "cached": gpu.schedule_cached,
}

def build_tvm(gemm, name):
    # 复用旧调度函数，其内部会打印长 IR，这里不影响正式计时
    with contextlib.redirect_stdout(io.StringIO()):
        scheduled = SCHEDULES[name](gemm)
        target = tvm.target.Target({"kind": "cuda", "arch": "sm_120"})
        executable = tvm.build(scheduled, target=target)
    return executable # 这里返回的是一个已经被编译好、加载在内存里的 GPU 动态链接库


def test_shape(m, n, k, dev, stream, blas, profile=None):
    print(f"\n===== M={m}, N={n}, K={k} =====")
    rng = np.random.default_rng(0)
    a_np = rng.uniform(-1, 1, (m, k)).astype(np.float32)
    b_np = rng.uniform(-1, 1, (k, n)).astype(np.float32)
    # 用 FP64 计算参考值，再转回 FP32，降低参考计算自身的累加误差
    expected = (a_np.astype(np.float64) @ b_np.astype(np.float64)).astype(np.float32)
    a = tvm.runtime.tensor(a_np, device=dev)
    b = tvm.runtime.tensor(b_np, device=dev)
    dev.sync()
    gemm = gpu.make_gemm(m, n, k)
    names = [profile] if profile else ["baseline", "cached", "cublas"]
    medians = {}

    for name in names:
        c = tvm.runtime.empty((m, n), "float32", device=dev)
        if name == "cublas":
            fn = lambda: blas.gemm(a, b, c, m, n, k)
        else:
            executable = build_tvm(gemm, name)
            kernel = executable["gemm"]
            fn = lambda: kernel(a, b, c)

        # 先确保结果正确，再允许进入任何性能比较。
        fn()
        check_cuda(cu.cudaStreamSynchronize(stream))
        dev.sync()
        result = c.numpy()
        np.testing.assert_allclose(result, expected, rtol=1e-4, atol=1e-4)
        print(name, "Correctness: PASS",
              "max abs error:", np.max(np.abs(result - expected)))

        if profile:
            continue  # profiler 只看一次目标 GEMM，不把重放开销混入耗时。

        samples = benchmark(fn, stream)
        us = float(np.median(samples))
        medians[name] = us
        # FLOP / μs / 1000 = GFLOP/s
        gflops = 2 * m * n * k / (us * 1000)
        print(name, "repeat means (us):", np.round(samples, 3))
        print(f"{name}: {us:.3f} us, {gflops:.2f} GFLOP/s")

    if not profile:
        print("Baseline/Cached speedup:", medians["baseline"] / medians["cached"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["baseline", "cached"])
    args = parser.parse_args()
    print("TVM:", tvm.__version__, tvm.__file__)
    dev = tvm.cuda(0)
    assert dev.exist, "GPU runtime unavailable"

    # 创建专门的 CUDA Stream，TVM kernel、cuBLAS、Event 都使用这个 stream
    raw_stream = dev.create_raw_stream() # 创建一个独立的 CUDA stream，这里返回一个整数，代表在底层c++中的原始指针地址
    dev.set_raw_stream(raw_stream) # 凡是在 dev 这张显卡上发射的 tvm kernel，都在这个 Stream 上执行
    stream = cu.cudaStream_t(raw_stream) # 类型包装：把 int 包装成 cu.cudaStream_t（ctypes.c_void_p）
    blas = None
    try:
        if not args.profile:
            blas = Cublas(raw_stream)
        test_shape(256, 256, 256, dev, stream, blas, args.profile)
        if not args.profile:
            test_shape(259, 257, 251, dev, stream, blas)
    finally:
        # 这两步很重要，在销毁资源之前，必须要强制 CPU 等待 stream 和整张显卡上的所有异步任务全部执行完毕，否则会引发驱动级段错误崩溃
        check_cuda(cu.cudaStreamSynchronize(stream))
        dev.sync()
        if blas is not None: # 只有在非 profile 模式下成功创建了 blas 实例时，才调用 cublasDestroy_v2 释放 cuBLAS 句柄和它内部申请的显存工作区
            blas.close()
        dev.set_raw_stream(0) # 把 TVM 当前设备绑定的执行流恢复成默认流
        dev.free_raw_stream(raw_stream) # 确认所有任务已同步完毕、且 TVM 已经解绑后，正式向 CUDA 驱动归还并销毁这条自定义流


if __name__ == "__main__":
    main()