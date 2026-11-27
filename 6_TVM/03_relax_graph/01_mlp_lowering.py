"""
python -u 01_mlp_lowering.py --device cpu --case tiny 2>&1 | tee artifacts/tiny_cpu.log
python -u 01_mlp_lowering.py --device cpu --case regular 2>&1 | tee artifacts/regular_cpu.log
python -u 01_mlp_lowering.py --device cpu --case boundary 2>&1 | tee artifacts/boundary_cpu.log

python -u 01_mlp_lowering.py --device cuda --case tiny 2>&1 | tee artifacts/tiny_cuda.log
python -u 01_mlp_lowering.py --device cuda --case regular 2>&1 | tee artifacts/regular_cuda.log
python -u 01_mlp_lowering.py --device cuda --case boundary 2>&1 | tee artifacts/boundary_cuda.log
"""
import argparse
from pathlib import Path

import numpy as np
import tvm
from tvm import relax
from tvm.s_tir import dlight as dl
from tvm.relax import script as R
from tvm.script import from_source, ir as I

# ----- 构建计算图并准备独立的 NumPy 对照 -----
MLP_SCRIPT = """@I.ir_module
class MLP:
    @R.function
    def main(
        x: R.Tensor((M, K), "float32"),
        w1: R.Tensor((K, N), "float32"),
        b1: R.Tensor((N,), "float32"),
        w2: R.Tensor((N, P), "float32"),
        b2: R.Tensor((P,), "float32"),
    ) -> R.Tensor((M, P), "float32"):
        with R.dataflow():
            a1 = R.matmul(x, w1)
            z1 = R.add(a1, b1)
            h = R.nn.relu(z1)
            a2 = R.matmul(h, w2)
            y = R.add(a2, b2)
            R.output(y)
        return y
"""

def make_mlp(m, k, n, p):
    # 通过 from_source 在解析 TVMScript 语法树时直接把 M, K, N, P 替换成具体的整数，从而生成静态 Shape 的 IRModule，
    # 方便后续 LegalizeOps 和 DLight 生成针对固定尺寸特化的循环边界
    return from_source(MLP_SCRIPT, extra_vars={"I": I, "R": R, "M": m, "K": k, "N": n, "P": p})

# 三组测试
CASES = {
    "tiny": (2, 2, 3, 2),
    "regular": (32, 128, 256, 64),
    "boundary": (37, 131, 259, 67),
}


def make_inputs(case):
    if case == "tiny":
        return tuple(np.array(value, dtype=np.float32) for value in (
            [[1, 0], [0, 1]],
            [[-3, 0, 2], [4, -5, 1]],
            [1, -2, 3],
            [[1, -1], [2, 0], [-1, 2]],
            [1, -2],
        ))

    m, k, n, p = CASES[case]
    rng = np.random.default_rng(0)
    shapes = ((m, k), (k, n), (n,), (n, p), (p,))
    return tuple(rng.uniform(-0.1, 0.1, shape).astype(np.float32) for shape in shapes)


def numpy_mlp(x, w1, b1, w2, b2):
    z1 = x @ w1 + b1
    h = np.maximum(z1, np.float32(0))
    return h @ w2 + b2

# ----- 保存 IR、为 CUDA 准备基础调度并编译 -----
def build_mlp(mod, device_name, directory):
    directory.mkdir(parents=True, exist_ok=True)
    # 保存最原始的 Relax 计算图（包含 R.matmul、R.add、R.nn.relu 等高层图算子）
    (directory / "00_relax.py").write_text(mod.script(), encoding="utf-8")

    legalized = relax.transform.LegalizeOps()(mod)
    # 保存高层算子已被拆解为对应的 @T.prim_func 朴素循环（matmul、add、relu），图内变为 R.call_tir 调用
    (directory / "01_legalized.py").write_text(legalized.script(), encoding="utf-8")

    prepared = legalized
    if device_name == "cuda":
        target = tvm.target.Target({"kind": "cuda", "arch": "sm_120"})
        device = tvm.cuda(0)
        if not device.exist:
            raise RuntimeError("TVM CUDA device 0 is unavailable")
        with target:
            # 这里必须手动调用一次 dl.gpu.Fallback()，因为 LegalizeOps 生成的 TensorIR 默认只有纯串行 for 循环，没有绑定任何 GPU 线程轴，如果直接扔给 CUDA 编译器，会因为缺乏线程绑定而报错
            prepared = dl.ApplyDefaultSchedule(dl.gpu.Fallback())(legalized)
        (directory / "02_scheduled.py").write_text(prepared.script(), encoding="utf-8")
    else:
        target = tvm.target.Target("llvm")
        device = tvm.cpu(0)

    # 选用 Relax 默认的通用编译流水线（包含图级优化、算子融合与内存规划等标准 Pass）。
    # 由于上一步 CUDA 分支已提前用 dl.gpu.Fallback() 完成了线程绑定（打上了 tirx.is_scheduled=True），
    # 流水线中的 FuseOps/FuseTIR 会跳过已调度的算子，从而保留 5 个独立的 Kernel 方便与前置 IR 逐个对照。
    pipeline = relax.get_pipeline("default")
    executable = tvm.compile(prepared, target=target, relax_pipeline=pipeline)
    return executable, device


def save_generated_code(executable, device_name, directory):
    # 当前构建把 LLVM 模块链接在 VM 可执行模块下。
    host_module, = executable.mod.imports
    (directory / "03_host.ll").write_text(host_module.inspect_source(), encoding="utf-8")
    if device_name == "cuda":
        cuda_module, = host_module.imports
        (directory / "04_device.cu").write_text(cuda_module.inspect_source(), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--case", choices=tuple(CASES), default="tiny")
    args = parser.parse_args()

    dimensions = CASES[args.case]
    directory = Path(__file__).resolve().parent / "artifacts" / f"{args.case}_{args.device}"
    mod = make_mlp(*dimensions)
    inputs = make_inputs(args.case)
    expected = numpy_mlp(*inputs)
    executable, device = build_mlp(mod, args.device, directory)
    save_generated_code(executable, args.device, directory)

    vm = relax.VirtualMachine(executable, device)
    tensors = [tvm.runtime.tensor(value, device=device) for value in inputs]
    output = vm["main"](*tensors)
    device.sync()
    actual = output.numpy()

    m, _, _, p = dimensions
    assert actual.shape == (m, p) and actual.dtype == np.float32
    if args.case == "tiny":
        np.testing.assert_array_equal(actual, [[-4, 8], [2, 1]])
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    error = np.max(np.abs(actual - expected))
    print(f"{args.case} {args.device} | shape={actual.shape} | dtype={actual.dtype} | "
          f"max_abs_error={error:.3e} | PASS")
    if args.case == "tiny":
        print(actual)
    print(f"Artifacts: {directory}")


if __name__ == "__main__":
    main()