# from tvm.script import ir as I
# from tvm.script import relax as R

@I.ir_module
class Module:
    @R.function
    def main(x: R.Tensor((37, 131), dtype="float32"), w1: R.Tensor((131, 259), dtype="float32"), b1: R.Tensor((259,), dtype="float32"), w2: R.Tensor((259, 67), dtype="float32"), b2: R.Tensor((67,), dtype="float32")) -> R.Tensor((37, 67), dtype="float32"):
        with R.dataflow():
            t0: R.Tensor((131, 37), dtype="float32") = R.permute_dims(x, axes=[1, 0])
            t1: R.Tensor((37, 131), dtype="float32") = R.permute_dims(t0, axes=[1, 0])
            a1: R.Tensor((37, 259), dtype="float32") = R.matmul(t1, w1, out_dtype=None)
            z1: R.Tensor((37, 259), dtype="float32") = R.add(a1, b1)
            h: R.Tensor((37, 259), dtype="float32") = R.nn.relu(z1)
            a2: R.Tensor((37, 67), dtype="float32") = R.matmul(h, w2, out_dtype=None)
            y: R.Tensor((37, 67), dtype="float32") = R.add(a2, b2)
            R.output(y)
        return y