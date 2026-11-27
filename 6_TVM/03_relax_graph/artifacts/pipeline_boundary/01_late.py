# from tvm.script import ir as I
# from tvm.script import tirx as T
# from tvm.tirx.layout import Axis
# from tvm.script import relax as R

@I.ir_module
class Module:
    @T.prim_func(private=True, s_tir=True)
    def add(a1: T.Buffer((T.int64(37), T.int64(259)), "float32"), b1: T.Buffer((T.int64(259),), "float32"), T_add: T.Buffer((T.int64(37), T.int64(259)), "float32")):
        T.func_attr({"tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(37), T.int64(259)):
            with T.sblock("T_add"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(a1[v_ax0, v_ax1], b1[v_ax1])
                T.writes(T_add[v_ax0, v_ax1])
                T_add[v_ax0, v_ax1] = a1[v_ax0, v_ax1] + b1[v_ax1]

    @T.prim_func(private=True, s_tir=True)
    def add1(a2: T.Buffer((T.int64(37), T.int64(67)), "float32"), b2: T.Buffer((T.int64(67),), "float32"), T_add: T.Buffer((T.int64(37), T.int64(67)), "float32")):
        T.func_attr({"tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(37), T.int64(67)):
            with T.sblock("T_add"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(a2[v_ax0, v_ax1], b2[v_ax1])
                T.writes(T_add[v_ax0, v_ax1])
                T_add[v_ax0, v_ax1] = a2[v_ax0, v_ax1] + b2[v_ax1]

    @T.prim_func(private=True, s_tir=True)
    def matmul(t1: T.Buffer((T.int64(37), T.int64(131)), "float32"), w1: T.Buffer((T.int64(131), T.int64(259)), "float32"), matmul: T.Buffer((T.int64(37), T.int64(259)), "float32")):
        T.func_attr({"tirx.noalias": True})
        # with T.sblock("root"):
        for i0, i1, k in T.grid(T.int64(37), T.int64(259), T.int64(131)):
            with T.sblock("matmul"):
                v_i0, v_i1, v_k = T.axis.remap("SSR", [i0, i1, k])
                T.reads(t1[v_i0, v_k], w1[v_k, v_i1])
                T.writes(matmul[v_i0, v_i1])
                with T.init():
                    matmul[v_i0, v_i1] = T.float32(0.0)
                matmul[v_i0, v_i1] = matmul[v_i0, v_i1] + t1[v_i0, v_k] * w1[v_k, v_i1]

    @T.prim_func(private=True, s_tir=True)
    def matmul1(h: T.Buffer((T.int64(37), T.int64(259)), "float32"), w2: T.Buffer((T.int64(259), T.int64(67)), "float32"), matmul: T.Buffer((T.int64(37), T.int64(67)), "float32")):
        T.func_attr({"tirx.noalias": True})
        # with T.sblock("root"):
        for i0, i1, k in T.grid(T.int64(37), T.int64(67), T.int64(259)):
            with T.sblock("matmul"):
                v_i0, v_i1, v_k = T.axis.remap("SSR", [i0, i1, k])
                T.reads(h[v_i0, v_k], w2[v_k, v_i1])
                T.writes(matmul[v_i0, v_i1])
                with T.init():
                    matmul[v_i0, v_i1] = T.float32(0.0)
                matmul[v_i0, v_i1] = matmul[v_i0, v_i1] + h[v_i0, v_k] * w2[v_k, v_i1]

    @T.prim_func(private=True, s_tir=True)
    def relu(z1: T.Buffer((T.int64(37), T.int64(259)), "float32"), compute: T.Buffer((T.int64(37), T.int64(259)), "float32")):
        T.func_attr({"tirx.noalias": True})
        # with T.sblock("root"):
        for i0, i1 in T.grid(T.int64(37), T.int64(259)):
            with T.sblock("compute"):
                v_i0, v_i1 = T.axis.remap("SS", [i0, i1])
                T.reads(z1[v_i0, v_i1])
                T.writes(compute[v_i0, v_i1])
                compute[v_i0, v_i1] = T.max(z1[v_i0, v_i1], T.float32(0.0))

    @T.prim_func(private=True, s_tir=True)
    def transpose(x: T.Buffer((T.int64(37), T.int64(131)), "float32"), T_transpose: T.Buffer((T.int64(131), T.int64(37)), "float32")):
        T.func_attr({"tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(131), T.int64(37)):
            with T.sblock("T_transpose"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(x[v_ax1, v_ax0])
                T.writes(T_transpose[v_ax0, v_ax1])
                T_transpose[v_ax0, v_ax1] = x[v_ax1, v_ax0]

    @T.prim_func(private=True, s_tir=True)
    def transpose1(t0: T.Buffer((T.int64(131), T.int64(37)), "float32"), T_transpose: T.Buffer((T.int64(37), T.int64(131)), "float32")):
        T.func_attr({"tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(37), T.int64(131)):
            with T.sblock("T_transpose"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(t0[v_ax1, v_ax0])
                T.writes(T_transpose[v_ax0, v_ax1])
                T_transpose[v_ax0, v_ax1] = t0[v_ax1, v_ax0]

    @R.function
    def main(x: R.Tensor((37, 131), dtype="float32"), w1: R.Tensor((131, 259), dtype="float32"), b1: R.Tensor((259,), dtype="float32"), w2: R.Tensor((259, 67), dtype="float32"), b2: R.Tensor((67,), dtype="float32")) -> R.Tensor((37, 67), dtype="float32"):
        cls = Module
        with R.dataflow():
            t0 = R.call_tir(cls.transpose, (x,), out_ty=R.Tensor((131, 37), dtype="float32"))
            t1 = R.call_tir(cls.transpose1, (t0,), out_ty=R.Tensor((37, 131), dtype="float32"))
            a1 = R.call_tir(cls.matmul, (t1, w1), out_ty=R.Tensor((37, 259), dtype="float32"))
            z1 = R.call_tir(cls.add, (a1, b1), out_ty=R.Tensor((37, 259), dtype="float32"))
            h = R.call_tir(cls.relu, (z1,), out_ty=R.Tensor((37, 259), dtype="float32"))
            a2 = R.call_tir(cls.matmul1, (h, w2), out_ty=R.Tensor((37, 67), dtype="float32"))
            y = R.call_tir(cls.add1, (a2, b2), out_ty=R.Tensor((37, 67), dtype="float32"))
            R.output(y)
        return y