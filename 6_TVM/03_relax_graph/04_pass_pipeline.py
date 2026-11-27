"""
python -u 04_pass_pipeline.py --case regular 2>&1 | tee pass_pipeline_regular.log
python -u 04_pass_pipeline.py --case boundary 2>&1 | tee pass_pipeline_boundary.log

nsys profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=true --output=artifacts/pipeline_regular/late_trace python -u 04_pass_pipeline.py --variant late --profile 2>&1 | tee pass_pipeline_profile.log
nsys stats --report cuda_gpu_kern_sum artifacts/pipeline_regular/late_trace.nsys-rep 2>&1 | tee pass_pipeline_launches.log
"""
import argparse
import importlib
from pathlib import Path
import time

import numpy as np
import tvm
from tvm import relax
from tvm.relax import script as R
from tvm.script import from_source, ir as I

# 复用前面的实验内容
mlp = importlib.import_module("01_mlp_lowering") # 提供基础 MLP 的 TVMScript 源码模板（MLP_SCRIPT）以及维度配置（CASES）
rewrite = importlib.import_module("02_remove_inverse_permute") # 提供第 2 节实现的互逆转置消除 Pas
fusion = importlib.import_module("03_mlp_fusion") # 提供第 3 节实现的算子融合与 CUDA 构建流水线


def make_graph(case):
    # 读取测试尺寸
    m, k, n, p = mlp.CASES[case]
    # 定向替换，人为制造冗余
    original = "a1 = R.matmul(x, w1)" # 找到第一层矩阵乘法，在它前面塞入两次连续的二维转置
    replacement = (
        "t0 = R.permute_dims(x, axes=[1, 0])\n"
        "            t1 = R.permute_dims(t0, axes=[1, 0])\n"
        "            a1 = R.matmul(t1, w1)"
    )
    assert mlp.MLP_SCRIPT.count(original) == 1
    script = mlp.MLP_SCRIPT.replace(original, replacement)
    # 动态解析为 TVM IRModule
    return from_source(
        script, extra_vars={"I": I, "R": R, "M": m, "K": k, "N": n, "P": p}
    )

# 明确计时范围
def measure(vm, tensors, device, number=100, repeat=5):
    run = vm["main"] # 调用入口
    for _ in range(10): # 预热10次
        run(*tensors)
    device.sync()

    samples = []
    for _ in range(repeat):
        device.sync()
        start = time.perf_counter()
        for _ in range(number): # 连续调用100次
            run(*tensors)
        device.sync() # 等待GPU工作结束
        elapsed = time.perf_counter() - start
        samples.append(elapsed * 1e6 / number) # 计算平均值
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("regular", "boundary"), default="regular")
    parser.add_argument("--variant", choices=("all", "early", "late", "early_fused"), default="all")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent / "artifacts" / f"pipeline_{args.case}"
    root.mkdir(parents=True, exist_ok=True)
    mod = make_graph(args.case)
    (root / "00_input.py").write_text(mod.script(), encoding="utf-8")
    print("===== Input =====")
    print(mod["main"].script())

    # ----- 只交换两个 Pass 的顺序 -----
    early_pipeline = tvm.transform.Sequential([
        rewrite.remove_inverse_permute,
        relax.transform.LegalizeOps(),
    ])
    late_pipeline = tvm.transform.Sequential([
        relax.transform.LegalizeOps(),
        rewrite.remove_inverse_permute,
    ])
    early = early_pipeline(mod) # 预计7个独立算子
    late = late_pipeline(mod) # 预计5个独立算子

    # ----- 接上融合，检查代码和实际执行 -----
    # late：反面教材：PASS 顺序错误 + 未融合
    # early：正确图重写 + 未融合
    # early_fused：完整的标准优化流水线：图重写 + 算子融合 ——— 预计4个独立算子
    for name, candidate in [("early", early), ("late", late)]:
        (root / f"01_{name}.py").write_text(candidate.script(), encoding="utf-8")
        print(f"===== {name} =====")
        print(candidate["main"].script())

        fusion_pipeline = tvm.transform.Sequential([
        # AnnotateTIROpPattern 扫描 IRModule 中的每一个底层 TensorIR 函数（T.prim_func），分析它内部的循环和数组下标访问规律，然后给这个函数打上一个模式标签（op_pattern 属性），告诉后面的 FuseOps() 这个算子“长什么样、能不能和别人融合、怎么融合
        relax.transform.AnnotateTIROpPattern(), 
        relax.transform.FuseOps(), # 负责在计算图（Relax）层面把可融合的算子“划组打包”进同一个局部子函数
        relax.transform.FuseTIR(), # 责在底层张量（TensorIR）层面把同一组内的多个独立 PrimFunc 循环代码真正合并成一个 PrimFunc
    ])
        
    early_fused = fusion_pipeline(early)
    (root / "02_early_fused.py").write_text(early_fused.script(), encoding="utf-8")
    candidates = {"early": early, "late": late, "early_fused": early_fused}
    names = list(candidates) if args.variant == "all" else [args.variant]

    target = tvm.target.Target({"kind": "cuda", "arch": "sm_120"})
    device = tvm.cuda(0)
    if not device.exist:
        raise RuntimeError("TVM CUDA device 0 is unavailable")
    inputs = mlp.make_inputs(args.case)
    expected = mlp.numpy_mlp(*inputs)
    tensors = [tvm.runtime.tensor(value, device=device) for value in inputs]
    runners = {}

    for name in names:
        # 复用 mlp_fused 构建函数
        executable, _, source = fusion.build_cuda(candidates[name], target)
        (root / f"{name}.cu").write_text(source, encoding="utf-8")
        # 统计kernel数量
        kernel_count = sum(
            "__global__" in line and line.rstrip().endswith("{")
            for line in source.splitlines()
        )
        vm = relax.VirtualMachine(executable, device)
        result = vm["main"](*tensors)
        device.sync()
        actual = result.numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        print(f"{name}: CUDA definitions={kernel_count}, correctness PASS, "
              f"max_abs_error={np.max(np.abs(actual - expected)):.3e}")
        runners[name] = vm

    # ----- 计时 -----
    if args.profile:
        return

    medians = {}
    for name, vm in runners.items():
        samples = measure(vm, tensors, device)
        medians[name] = float(np.median(samples))
        print(f"{name}: repeat means (us) = {np.round(samples, 3)}")
        print(f"{name}: median (us) = {medians[name]:.3f}")

    if args.variant == "all":
        print(f"Order comparison, late/early = "
              f"{medians['late'] / medians['early']:.3f}")
        print(f"Fusion comparison, early/early_fused = "
              f"{medians['early'] / medians['early_fused']:.3f}")


if __name__ == "__main__":
    main()