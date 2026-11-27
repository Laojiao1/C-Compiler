"""
python -u 00_bias_lowering.py 2>&1 | tee artifacts/bias_lowering_.log"""
import numpy as np
import tvm
from tvm import relax
from tvm.relax import script as R
from tvm.script import ir_module

@ir_module
class BiasGraph:
    @R.function
    def main(
        a: R.Tensor((2, 3), "float32"),
        # b: R.Tensor((3,), "float32")) -> R.Tensor((2, 3), "float32"
        b: R.Tensor((2, 1), "float32")) -> R.Tensor((2, 3), "float32"
    ):
        with R.dataflow():
            out = R.add(a, b)
            R.output(out)
        return out

# 先单独执行合法化，观察一次 PASS 带来的 IR 变化
# LegalizeOps 将上层 Relax 抽象算子，降级 lowering 翻译乘底层的 TensorIR 函数，并用 R.call_tir 建立跨层调用关系的 PASS
# 只有经过 LegalizeOps 落地成具体的 @T.prim_func 后，后续的算子融合（FuseOps / FuseTIR）和底层硬件调度（s_tir.Schedule）才有具体的代码实体可以操作
# R.call_tir 是连接 Relax 与 TensorIR 的桥梁：在本例中，就是将上层图 IR 里的输入 A 和 输入 B 以及根据 out_ty 新建的输出 C 拼接成底层的 A, B, C 三个 buffer，直接送进下层算子级 IR 的提前分配好的显存中。
# 这种模式叫做 DPS（目标传递风格），好处是编译器在编译期就能看清整张计算图所有中间张量的生命周期，从而对 out_ty 申请的显存做全局复用
lowered = relax.transform.LegalizeOps()(BiasGraph)
print("===== Relax =====")
print(BiasGraph.script())
print("===== After LegalizeOps =====")
print(lowered.script())

a = np.array([[-3, 0, 2], [4, -5, 1]], dtype=np.float32)
# b = np.array([1, -2, 3], dtype=np.float32)
b = np.array([[10],[20]], dtype=np.float32)
# expected = np.array([[-2, -2, 5], [5, -7, 4]], dtype=np.float32)
expected = np.array([[7, 10, 12], [24, 15, 21]], dtype=np.float32)

executable = tvm.compile(lowered, target="llvm")
vm = relax.VirtualMachine(executable, tvm.cpu())
actual = vm["main"](tvm.runtime.tensor(a), tvm.runtime.tensor(b)).numpy()
np.testing.assert_array_equal(actual, expected)
print("PASS")
print(actual)