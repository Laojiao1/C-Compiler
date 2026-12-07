"""
python -u 05_memory_plan.py --variant baseline 2>&1 | tee logs/plan_baseline.log
python -u 05_memory_plan.py --variant keep_a1 2>&1 | tee logs/plan_keep_a1.log"""
import argparse
import importlib
from pathlib import Path
import sys

import numpy as np
import tvm
from tvm import relax

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "03_relax_graph"))
mlp = importlib.import_module("01_mlp_lowering")


def make_graph(case, variant):
    m, k, n, p = mlp.CASES[case]
    if variant == "baseline":
        return mlp.make_mlp(m, k, n, p)
    old = "a2 = R.matmul(h, w2)"
    new = "h2 = R.add(h, a1)\n            a2 = R.matmul(h2, w2)"
    assert mlp.MLP_SCRIPT.count(old) == 1
    return mlp.from_source(
        mlp.MLP_SCRIPT.replace(old, new),
        extra_vars={"I": mlp.I, "R": mlp.R, "M": m, "K": k, "N": n, "P": p},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("regular", "boundary"), default="regular")
    parser.add_argument("--variant", choices=("baseline", "keep_a1"), required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or ROOT / "artifacts" / f"plan_{args.case}_{args.variant}"
    out.mkdir(parents=True, exist_ok=True)

    prefix = tvm.transform.Sequential([
        # 1. 高层 Relax 算子降级为 call_tir + TensorIR 函数
        relax.transform.LegalizeOps(), 
        # 2. 解除 DataflowBlock 约束，允许插入带副作用的内存操作
        relax.transform.ToNonDataflow(),  
        # 3. 关闭纯函数检查（因为显式写内存 buffer 属于有副作用操作）
        relax.transform.RemovePurityChecking(),  
        # 4. 【最关键】把纯函数式的 call_tir 改写成“先 alloc_tensor，再就地写入”
        relax.transform.CallTIRRewrite(),        
    ])
    before = prefix(make_graph(args.case, args.variant))
    planned = relax.transform.StaticPlanBlockMemory()(before)
    lowered = relax.transform.LowerAllocTensor()(planned)
    for name, mod in [("00_before.py", before), ("01_planned.py", planned),
                      ("02_lowered.py", lowered)]:
        (out / name).write_text(mod.script(), encoding="utf-8")

        values = mlp.make_inputs(args.case)
    x, w1, b1, w2, b2 = values
    a1 = x @ w1
    h = np.maximum(a1 + b1, np.float32(0))
    second_input = h if args.variant == "baseline" else h + a1
    expected = second_input @ w2 + b2
    executable = tvm.compile(planned, target="llvm")
    vm = relax.VirtualMachine(executable, tvm.cpu())
    actual = vm["main"](*[tvm.runtime.tensor(v) for v in values]).numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    print(f"{args.variant}: correctness PASS | IR: {out}")


if __name__ == "__main__":
    main()