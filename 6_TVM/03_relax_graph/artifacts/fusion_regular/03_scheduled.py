# from tvm.script import ir as I
# from tvm.script import tirx as T
# from tvm.tirx.layout import Axis
# from tvm.script import relax as R

@I.ir_module
class Module:
    @T.prim_func(private=True, s_tir=True)
    def fused_matmul1_add1(h: T.Buffer((T.int64(32), T.int64(256)), "float32"), w2: T.Buffer((T.int64(256), T.int64(64)), "float32"), b2: T.Buffer((T.int64(64),), "float32"), T_add_intermediate: T.Buffer((T.int64(32), T.int64(64)), "float32")):
        T.func_attr({"tirx.is_scheduled": True, "tirx.noalias": True})
        # with T.sblock("root"):
        matmul_intermediate = T.sblock_alloc_buffer((T.int64(32), T.int64(64)))
        for ax0_ax1_fused_0 in T.thread_binding(T.int64(2), thread="blockIdx.x"):
            for ax0_ax1_fused_1 in T.thread_binding(T.int64(1024), thread="threadIdx.x"):
                with T.sblock("matmul_init"):
                    v0 = T.axis.spatial(T.int64(32), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) // T.int64(64))
                    v1 = T.axis.spatial(T.int64(64), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) % T.int64(64))
                    T.reads()
                    T.writes(matmul_intermediate[v0, v1])
                    matmul_intermediate[v0, v1] = T.float32(0.0)
                for ax2 in range(T.int64(256)):
                    with T.sblock("matmul_update"):
                        v0 = T.axis.spatial(T.int64(32), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) // T.int64(64))
                        v1 = T.axis.spatial(T.int64(64), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) % T.int64(64))
                        v2 = T.axis.reduce(T.int64(256), ax2)
                        T.reads(matmul_intermediate[v0, v1], h[v0, v2], w2[v2, v1])
                        T.writes(matmul_intermediate[v0, v1])
                        matmul_intermediate[v0, v1] = matmul_intermediate[v0, v1] + h[v0, v2] * w2[v2, v1]
        for ax0_ax1_fused_0 in T.thread_binding(T.int64(2), thread="blockIdx.x"):
            for ax0_ax1_fused_1 in T.thread_binding(T.int64(1024), thread="threadIdx.x"):
                with T.sblock("T_add"):
                    v0 = T.axis.spatial(T.int64(32), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) // T.int64(64))
                    v1 = T.axis.spatial(T.int64(64), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) % T.int64(64))
                    T.reads(matmul_intermediate[v0, v1], b2[v1])
                    T.writes(T_add_intermediate[v0, v1])
                    T_add_intermediate[v0, v1] = matmul_intermediate[v0, v1] + b2[v1]

    @T.prim_func(private=True, s_tir=True)
    def fused_matmul_add_relu(x: T.Buffer((T.int64(32), T.int64(128)), "float32"), w1: T.Buffer((T.int64(128), T.int64(256)), "float32"), b1: T.Buffer((T.int64(256),), "float32"), compute_intermediate: T.Buffer((T.int64(32), T.int64(256)), "float32")):
        T.func_attr({"tirx.is_scheduled": True, "tirx.noalias": True})
        # with T.sblock("root"):
        matmul_intermediate = T.sblock_alloc_buffer((T.int64(32), T.int64(256)))
        for ax0_ax1_fused_0 in T.thread_binding(T.int64(8), thread="blockIdx.x"):
            for ax0_ax1_fused_1 in T.thread_binding(T.int64(1024), thread="threadIdx.x"):
                with T.sblock("matmul_init"):
                    v0 = T.axis.spatial(T.int64(32), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) // T.int64(256))
                    v1 = T.axis.spatial(T.int64(256), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) % T.int64(256))
                    T.reads()
                    T.writes(matmul_intermediate[v0, v1])
                    matmul_intermediate[v0, v1] = T.float32(0.0)
                for ax2 in range(T.int64(128)):
                    with T.sblock("matmul_update"):
                        v0 = T.axis.spatial(T.int64(32), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) // T.int64(256))
                        v1 = T.axis.spatial(T.int64(256), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) % T.int64(256))
                        v2 = T.axis.reduce(T.int64(128), ax2)
                        T.reads(matmul_intermediate[v0, v1], x[v0, v2], w1[v2, v1])
                        T.writes(matmul_intermediate[v0, v1])
                        matmul_intermediate[v0, v1] = matmul_intermediate[v0, v1] + x[v0, v2] * w1[v2, v1]
        for ax0_ax1_fused_0 in T.thread_binding(T.int64(8), thread="blockIdx.x"):
            for ax0_ax1_fused_1 in T.thread_binding(T.int64(1024), thread="threadIdx.x"):
                with T.sblock("compute"):
                    v0 = T.axis.spatial(T.int64(32), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) // T.int64(256))
                    v1 = T.axis.spatial(T.int64(256), (ax0_ax1_fused_0 * T.int64(1024) + ax0_ax1_fused_1) % T.int64(256))
                    T.reads(matmul_intermediate[v0, v1], b1[v1])
                    T.writes(compute_intermediate[v0, v1])
                    compute_intermediate[v0, v1] = T.max(matmul_intermediate[v0, v1] + b1[v1], T.float32(0.0))

    @R.function
    def main(x: R.Tensor((32, 128), dtype="float32"), w1: R.Tensor((128, 256), dtype="float32"), b1: R.Tensor((256,), dtype="float32"), w2: R.Tensor((256, 64), dtype="float32"), b2: R.Tensor((64,), dtype="float32")) -> R.Tensor((32, 64), dtype="float32"):
        cls = Module
        with R.dataflow():
            lv = R.call_tir(cls.fused_matmul_add_relu, (x, w1, b1), out_ty=R.Tensor((32, 256), dtype="float32"))
            gv = R.call_tir(cls.fused_matmul1_add1, (lv, w2, b2), out_ty=R.Tensor((32, 64), dtype="float32"))
            R.output(gv)
        return gv