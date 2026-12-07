# from tvm.script import ir as I
# from tvm.script import relax as R

@I.ir_module
class Module:
    @R.function
    def main(x: R.Tensor((1003,), dtype="float32"), y: R.Tensor((1003,), dtype="float32")) -> R.Tensor((1003,), dtype="float32"):
        z = R.call_dps_packed("course.vector_add", (x, y), out_ty=R.Tensor((1003,), dtype="float32"))
        return z