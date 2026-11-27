from tvm.script import ir as I
# from tvm.script import tirx as T
from tvm.tirx import script as T
from tvm.tirx.layout import Axis
from tvm.script import relax as R

@I.ir_module
class Module:
    @T.prim_func(private=True, s_tir=True)
    def add(a1: T.Buffer((T.int64(37), T.int64(259)), "float32"), b1: T.Buffer((T.int64(259),), "float32"), T_add: T.Buffer((T.int64(37), T.int64(259)), "float32")):
        T.func_attr({"tirx.is_scheduled": True, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_fused_0 in T.thread_binding(T.int64(10), thread="blockIdx.x"):
            for ax0_ax1_fused_1 in T.thread_binding(T.int64(1024), thread="threadIdx.x"):
                with T.sblock("T_add"):
                    v0 = T.axis.spatial(T.int64(37), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) // T.int64(259))
                    v1 = T.axis.spatial(T.int64(259), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) % T.int64(259))
                    T.where(ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1 < T.int64(9583))
                    T.reads(a1[v0, v1], b1[v1])
                    T.writes(T_add[v0, v1])
                    T_add[v0, v1] = a1[v0, v1] + b1[v1]

    @T.prim_func(private=True, s_tir=True)
    def add1(a2: T.Buffer((T.int64(37), T.int64(67)), "float32"), b2: T.Buffer((T.int64(67),), "float32"), T_add: T.Buffer((T.int64(37), T.int64(67)), "float32")):
        T.func_attr({"tirx.is_scheduled": True, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_fused_0 in T.thread_binding(T.int64(3), thread="blockIdx.x"):
            for ax0_ax1_fused_1 in T.thread_binding(T.int64(1024), thread="threadIdx.x"):
                with T.sblock("T_add"):
                    v0 = T.axis.spatial(T.int64(37), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) // T.int64(67))
                    v1 = T.axis.spatial(T.int64(67), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) % T.int64(67))
                    T.where(ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1 < T.int64(2479))
                    T.reads(a2[v0, v1], b2[v1])
                    T.writes(T_add[v0, v1])
                    T_add[v0, v1] = a2[v0, v1] + b2[v1]

    @T.prim_func(private=True, s_tir=True)
    def matmul(x: T.Buffer((T.int64(37), T.int64(131)), "float32"), w1: T.Buffer((T.int64(131), T.int64(259)), "float32"), matmul: T.Buffer((T.int64(37), T.int64(259)), "float32")):
        T.func_attr({"tirx.is_scheduled": True, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_fused_0 in T.thread_binding(T.int64(10), thread="blockIdx.x"):
            for ax0_ax1_fused_1 in T.thread_binding(T.int64(1024), thread="threadIdx.x"):
                with T.sblock("matmul_init"):
                    v0 = T.axis.spatial(T.int64(37), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) // T.int64(259))
                    v1 = T.axis.spatial(T.int64(259), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) % T.int64(259))
                    T.where(ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1 < T.int64(9583))
                    T.reads()
                    T.writes(matmul[v0, v1])
                    matmul[v0, v1] = T.float32(0.0)
                for ax2 in range(T.int64(131)):
                    with T.sblock("matmul_update"):
                        v0 = T.axis.spatial(T.int64(37), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) // T.int64(259))
                        v1 = T.axis.spatial(T.int64(259), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) % T.int64(259))
                        v2 = T.axis.reduce(T.int64(131), ax2)
                        T.where(ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1 < T.int64(9583))
                        T.reads(matmul[v0, v1], x[v0, v2], w1[v2, v1])
                        T.writes(matmul[v0, v1])
                        matmul[v0, v1] = matmul[v0, v1] + x[v0, v2] * w1[v2, v1]

    @T.prim_func(private=True, s_tir=True)
    def matmul1(h: T.Buffer((T.int64(37), T.int64(259)), "float32"), w2: T.Buffer((T.int64(259), T.int64(67)), "float32"), matmul: T.Buffer((T.int64(37), T.int64(67)), "float32")):
        T.func_attr({"tirx.is_scheduled": True, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_fused_0 in T.thread_binding(T.int64(3), thread="blockIdx.x"):
            for ax0_ax1_fused_1 in T.thread_binding(T.int64(1024), thread="threadIdx.x"):
                with T.sblock("matmul_init"):
                    v0 = T.axis.spatial(T.int64(37), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) // T.int64(67))
                    v1 = T.axis.spatial(T.int64(67), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) % T.int64(67))
                    T.where(ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1 < T.int64(2479))
                    T.reads()
                    T.writes(matmul[v0, v1])
                    matmul[v0, v1] = T.float32(0.0)
                for ax2 in range(T.int64(259)):
                    with T.sblock("matmul_update"):
                        v0 = T.axis.spatial(T.int64(37), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) // T.int64(67))
                        v1 = T.axis.spatial(T.int64(67), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) % T.int64(67))
                        v2 = T.axis.reduce(T.int64(259), ax2)
                        T.where(ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1 < T.int64(2479))
                        T.reads(matmul[v0, v1], h[v0, v2], w2[v2, v1])
                        T.writes(matmul[v0, v1])
                        matmul[v0, v1] = matmul[v0, v1] + h[v0, v2] * w2[v2, v1]

    @T.prim_func(private=True, s_tir=True)
    def relu(z1: T.Buffer((T.int64(37), T.int64(259)), "float32"), compute: T.Buffer((T.int64(37), T.int64(259)), "float32")):
        T.func_attr({"tirx.is_scheduled": True, "tirx.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_fused_0 in T.thread_binding(T.int64(10), thread="blockIdx.x"):
            for ax0_ax1_fused_1 in T.thread_binding(T.int64(1024), thread="threadIdx.x"):
                with T.sblock("compute"):
                    v0 = T.axis.spatial(T.int64(37), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) // T.int64(259))
                    v1 = T.axis.spatial(T.int64(259), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) % T.int64(259))
                    T.where(ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1 < T.int64(9583))
                    T.reads(z1[v0, v1])
                    T.writes(compute[v0, v1])
                    compute[v0, v1] = T.max(z1[v0, v1], T.float32(0.0))

    @R.function
    def main(x: R.Tensor((37, 131), dtype="float32"), w1: R.Tensor((131, 259), dtype="float32"), b1: R.Tensor((259,), dtype="float32"), w2: R.Tensor((259, 67), dtype="float32"), b2: R.Tensor((67,), dtype="float32")) -> R.Tensor((37, 67), dtype="float32"):
        cls = Module
        with R.dataflow():
            a1 = R.call_tir(cls.matmul, (x, w1), out_ty=R.Tensor((37, 259), dtype="float32"))
            z1 = R.call_tir(cls.add, (a1, b1), out_ty=R.Tensor((37, 259), dtype="float32"))
            h = R.call_tir(cls.relu, (z1,), out_ty=R.Tensor((37, 259), dtype="float32"))
            a2 = R.call_tir(cls.matmul1, (h, w2), out_ty=R.Tensor((37, 67), dtype="float32"))
            y = R.call_tir(cls.add1, (a2, b2), out_ty=R.Tensor((37, 67), dtype="float32"))
            R.output(y)
        return y