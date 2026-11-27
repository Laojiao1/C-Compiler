"""
python -u 03_mlp_fusion.py --case regular 2>&1 | tee mlp_fusion_regular.log
python -u 03_mlp_fusion.py --case boundary 2>&1 | tee mlp_fusion_boundary.log

nsys profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=true --output=artifacts/fusion_regular/trace python -u 03_mlp_fusion.py --case regular 2>&1 | tee mlp_fusion_profile.log

nsys stats --report cuda_gpu_kern_sum artifacts/fusion_regular/trace.nsys-rep 2>&1 | tee mlp_fusion_launches.log

"""
import argparse
import importlib
from pathlib import Path

import numpy as np
import tvm
from tvm import relax
from tvm.s_tir import dlight as dl

mlp = importlib.import_module("01_mlp_lowering")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("regular", "boundary"), default="regular")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent / "artifacts" / f"fusion_{args.case}"
    root.mkdir(parents=True, exist_ok=True)

    mod = mlp.make_mlp(*mlp.CASES[args.case])
    # LegalizeOps 将高层语义算子降级为底层 TensorIR循环实现，并通过 R.call_tir 调用。此时每个算子都是独立的 PrimFunc
    legalized = relax.transform.LegalizeOps()(mod)

    (root / "00_legalized.py").write_text(legalized.script(), encoding="utf-8")
    # AnnotateTIROpPattern 模式标注：分析每个底层 PrimFunc 的计算特征，并给函数打上元数据标签
    annotated = relax.transform.AnnotateTIROpPattern()(legalized)

    # FuseOps 图分组，根据上一步标注的 op_pattern 和数据依赖关系，在 Relax 计算图层面决定哪些算子可以合并
    # 它会把可以融合的算子提取出来，包装进一个新的局部内联函数（带有 Primitive=1 属性的 Relax 子函数），但此时内部依然是多个独立的 call_tir
    grouped = relax.transform.FuseOps()(annotated)
    (root / "01_grouped.py").write_text(grouped.script(), encoding="utf-8")

    print("===== After FuseOps =====")
    print(grouped.script())

    # FuseTIR：TIR 级内联融合：真正把同一个融合组内的多个 PrimFunc 合并成单个 PrimFunc
    # 原本中间写回全局显存（Global Memory）的临时张量会被消除，合并为寄存器或局部循环内的计算，从而大幅减少 GPU 访存开销
    fused = relax.transform.FuseTIR()(grouped)
    (root / "02_fused.py").write_text(fused.script(), encoding="utf-8")
    print("===== After FuseTIR =====")
    print(fused.script())

    target = tvm.target.Target({"kind": "cuda", "arch": "sm_120"})
    device = tvm.cuda(0)
    if not device.exist:
        raise RuntimeError("TVM CUDA device 0 is unavailable")
    inputs = mlp.make_inputs(args.case)
    expected = mlp.numpy_mlp(*inputs)
    tensors = [tvm.runtime.tensor(value, device=device) for value in inputs]

    for name, candidate, filename in [
        ("baseline", legalized, "04_baseline.cu"),
        ("fused", fused, "05_fused.cu"),
    ]:
        executable, scheduled, source = build_cuda(candidate, target)
        (root / filename).write_text(source, encoding="utf-8")
        if name == "fused":
            (root / "03_scheduled.py").write_text(scheduled.script(), encoding="utf-8")

        # 对比验证：
        kernels = [
            line for line in source.splitlines()
            # 通过统计 .cu 源码中 __global__ 函数定义的数量直观验证融合效果
            if "__global__" in line and line.rstrip().endswith("{")
        ]
        print(f"{name}: CUDA kernel definitions = {len(kernels)}")
        for line in kernels:
            print(line)

        # GPU 运行
        vm = relax.VirtualMachine(executable, device)
        result = vm["main"](*tensors)
        device.sync() # 等待 GPU 异步计算完成
        actual = result.numpy() # 将结果拷回 CPU
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5) # 做校验
        print(f"{name}: correctness PASS, max_abs_error = "
              f"{np.max(np.abs(actual - expected)):.3e}")


# 同时拿未融合的 legalized（baseline）和融合后的 fused 走一遍 build_cuda 进行对比
def build_cuda(mod, target):
    # 注意必须包裹在 with target: 上下文管理器中，调度器才能知道目标显卡的硬件参数（这里是 sm_120 架构）
    with target:
        # 生成的 PrimFunc 只有纯粹的串行 for 循环，没有绑定 GPU 线程，所以这里需要给所有 PrimFunc 自动绑定 blockIdx 和 threadIdx
        scheduled = dl.ApplyDefaultSchedule(dl.gpu.Fallback())(mod)

    # 将调度后的 IR 编译为底层可执行模块，采用 default 模式
    # 确保不再重复触发高层的自动融合 Pass，严格控制变量，只编译当前传入的 scheduled
    executable = tvm.compile(
        scheduled, target=target, relax_pipeline=relax.get_pipeline("default")
    )
    # 提取 .cu 源码
    host_module, = executable.mod.imports # executable.mod 是一个层级模块树：VM 根模块 -> CPU 宿主模块 -> GPU 设备模块
    cuda_module, = host_module.imports # 通过连续解包拿到 cuda_module
    return executable, scheduled, cuda_module.inspect_source() # 调用 .inspect_source() 即可直接导出 CUDA 代码

if __name__ == "__main__":
    main()