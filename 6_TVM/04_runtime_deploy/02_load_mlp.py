"""
加载端
CPU 验证：
python -u 02_load_mlp.py --bundle artifacts/tiny_cpu 2>&1 | tee logs/load_tiny_cpu.log

GPU 验证：
python -u 01_export_mlp.py --device cuda --case regular 2>&1 | tee logs/export_regular_cuda.log
python -u 02_load_mlp.py --bundle artifacts/regular_cuda 2>&1 | tee logs/load_regular_cuda.log
python -u 01_export_mlp.py --device cuda --case boundary 2>&1 | tee logs/export_boundary_cuda.log
python -u 02_load_mlp.py --bundle artifacts/boundary_cuda 2>&1 | tee logs/load_boundary_cuda.log

"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import tvm
from tvm.runtime.vm import VirtualMachine


def main():
    # ----- 第一步：读取文件，恢复运行时对象 -----
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--number", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.warmup < 0 or args.number < 1 or args.repeat < 1:
        parser.error("warmup must be >= 0; number and repeat must be >= 1")

    bundle = args.bundle.resolve()
    meta = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    with np.load(bundle / "inputs.npz", allow_pickle=False) as data:
        values = [data[name] for name in meta["arg_names"]] # 按约定的契约读取参数
    expected = np.load(bundle / "expected.npy", allow_pickle=False)
    for value, shape, dtype in zip(values, meta["shapes"], meta["dtypes"]):
        assert list(value.shape) == shape and str(value.dtype) == dtype # 运行之前，先检查 shape 和 dtype

    device = tvm.cpu(0) if meta["device"] == "cpu" else tvm.cuda(0)
    if not device.exist:
        raise RuntimeError(f"Device unavailable: {device}")

    # TVM Relax 运行时三步骤：
    start = time.perf_counter()
    # 1. 加载动态
    loaded = tvm.runtime.load_module(str(bundle / "model.so")) # 这里返回一个 TVMModule，完成二进制代码，尚未分配显存
    load_ms = (time.perf_counter() - start) * 1e3

    start = time.perf_counter()
    # 2. 实例化 Relax 虚拟机
    vm = VirtualMachine(loaded, device) # 这一步会把 TVMModule 绑定到指定的 device 上，并初始化内存分配器，常量池以及注册底层算子函数
    device.sync() # 记得加同步，确保之前所有排队的设备操作已彻底清空
    vm_init_ms = (time.perf_counter() - start) * 1e3
    run = vm["main"] # 获取编译后 IRModule 中入口函数 main 的可调用句柄，提前赋值给 run

    device.sync() # 阻塞 CPU 线程，直到 GPU 真正完成所有显存分配和 H2D 数据拷贝后才停止秒表，从而测出真实的端到端耗时
    start = time.perf_counter()
    # 3. Host 到 Device 的数据拷贝
    tensors = [tvm.runtime.tensor(value, device=device) for value in values] # Host-to-Device (H2D) PCIe 数据拷贝
    device.sync()
    input_prepare_ms = (time.perf_counter() - start) * 1e3 # 记录数据传输的开销时间

    # ----- 第二步：首次调用与预热后执行 -----
    device.sync()
    start = time.perf_counter()
    first_output = run(*tensors) # 首次调用，返回的是一个驻留在GPU显存上的 TVM Tensor对象
    device.sync()
    first_call_ms = (time.perf_counter() - start) * 1e3

    start = time.perf_counter()
    first_actual = first_output.numpy() # 结果回传，触发 D2H 内存拷贝
    device.sync()
    output_fetch_ms = (time.perf_counter() - start) * 1e3
    assert list(first_actual.shape) == meta["output_shape"]
    assert first_actual.dtype == expected.dtype
    np.testing.assert_allclose(first_actual, expected, rtol=1e-4, atol=1e-5)
    del first_output

    # 预热
    for _ in range(args.warmup):
        run(*tensors)
    device.sync()

    samples_us = []
    for _ in range(args.repeat):
        device.sync()
        start = time.perf_counter()
        for _ in range(args.number):
            output = run(*tensors)
        device.sync()
        samples_us.append((time.perf_counter() - start) * 1e6 / args.number)
        # 每次测量完一批后，顺手对最后一次的 output 做一次 assert_allclose 校验并 del output。
        # 这样既保证了压测期间模型没有因为并发/内存复写出现静默计算错误，又完全不污染计时区间
        np.testing.assert_allclose(output.numpy(), expected, rtol=1e-4, atol=1e-5)
        del output

    print(f"load_pid={os.getpid()}, export_pid={meta['export_pid']}")
    print(f"device={device}, case={meta['case']}, runtime_tvm={tvm.__version__}")
    print(f"load_ms={load_ms:.3f}, vm_init_ms={vm_init_ms:.3f}")
    print(f"input_prepare_ms={input_prepare_ms:.3f}")
    print(f"first_call_ms={first_call_ms:.3f}, output_fetch_ms={output_fetch_ms:.3f}")
    print(f"warm_repeat_means_us={np.round(samples_us, 3).tolist()}")
    print(f"warm_median_us={np.median(samples_us):.3f}")
    print(f"max_abs_error={np.max(np.abs(first_actual - expected)):.3e} | PASS")
    if meta["case"] == "tiny":
        print(first_actual)


if __name__ == "__main__":
    main()

