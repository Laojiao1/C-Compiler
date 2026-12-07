# from tvm.script import ir as I
# from tvm.script import tirx as T
# from tvm.tirx.layout import Axis
# from tvm.script import relax as R

@I.ir_module
class Module:
    @T.prim_func(private=True, s_tir=True)
    def add(a1: T.Buffer((T.int64(32), T.int64(256)), "float32"), b1: T.Buffer((T.int64(256),), "float32"), T_add: T.Buffer((T.int64(32), T.int64(256)), "float32")):
        T.func_attr({"tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(32), T.int64(256)):
            with T.sblock("T_add"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(a1[v_ax0, v_ax1], b1[v_ax1])
                T.writes(T_add[v_ax0, v_ax1])
                T_add[v_ax0, v_ax1] = a1[v_ax0, v_ax1] + b1[v_ax1]

    @T.prim_func(private=True, s_tir=True)
    def add1(h: T.Buffer((T.int64(32), T.int64(256)), "float32"), a1: T.Buffer((T.int64(32), T.int64(256)), "float32"), T_add: T.Buffer((T.int64(32), T.int64(256)), "float32")):
        T.func_attr({"tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(32), T.int64(256)):
            with T.sblock("T_add"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(h[v_ax0, v_ax1], a1[v_ax0, v_ax1])
                T.writes(T_add[v_ax0, v_ax1])
                T_add[v_ax0, v_ax1] = h[v_ax0, v_ax1] + a1[v_ax0, v_ax1]

    @T.prim_func(private=True, s_tir=True)
    def add2(a2: T.Buffer((T.int64(32), T.int64(64)), "float32"), b2: T.Buffer((T.int64(64),), "float32"), T_add: T.Buffer((T.int64(32), T.int64(64)), "float32")):
        T.func_attr({"tirx.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(32), T.int64(64)):
            with T.sblock("T_add"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(a2[v_ax0, v_ax1], b2[v_ax1])
                T.writes(T_add[v_ax0, v_ax1])
                T_add[v_ax0, v_ax1] = a2[v_ax0, v_ax1] + b2[v_ax1]

    @T.prim_func(private=True, s_tir=True)
    def matmul(x: T.Buffer((T.int64(32), T.int64(128)), "float32"), w1: T.Buffer((T.int64(128), T.int64(256)), "float32"), matmul: T.Buffer((T.int64(32), T.int64(256)), "float32")):
        T.func_attr({"tirx.noalias": True})
        # with T.sblock("root"):
        for i0, i1, k in T.grid(T.int64(32), T.int64(256), T.int64(128)):
            with T.sblock("matmul"):
                v_i0, v_i1, v_k = T.axis.remap("SSR", [i0, i1, k])
                T.reads(x[v_i0, v_k], w1[v_k, v_i1])
                T.writes(matmul[v_i0, v_i1])
                with T.init():
                    matmul[v_i0, v_i1] = T.float32(0.0)
                matmul[v_i0, v_i1] = matmul[v_i0, v_i1] + x[v_i0, v_k] * w1[v_k, v_i1]

    @T.prim_func(private=True, s_tir=True)
    def matmul1(h2: T.Buffer((T.int64(32), T.int64(256)), "float32"), w2: T.Buffer((T.int64(256), T.int64(64)), "float32"), matmul: T.Buffer((T.int64(32), T.int64(64)), "float32")):
        T.func_attr({"tirx.noalias": True})
        # with T.sblock("root"):
        for i0, i1, k in T.grid(T.int64(32), T.int64(64), T.int64(256)):
            with T.sblock("matmul"):
                v_i0, v_i1, v_k = T.axis.remap("SSR", [i0, i1, k])
                T.reads(h2[v_i0, v_k], w2[v_k, v_i1])
                T.writes(matmul[v_i0, v_i1])
                with T.init():
                    matmul[v_i0, v_i1] = T.float32(0.0)
                matmul[v_i0, v_i1] = matmul[v_i0, v_i1] + h2[v_i0, v_k] * w2[v_k, v_i1]

    @T.prim_func(private=True, s_tir=True)
    def relu(z1: T.Buffer((T.int64(32), T.int64(256)), "float32"), compute: T.Buffer((T.int64(32), T.int64(256)), "float32")):
        T.func_attr({"tirx.noalias": True})
        # with T.sblock("root"):
        for i0, i1 in T.grid(T.int64(32), T.int64(256)):
            with T.sblock("compute"):
                v_i0, v_i1 = T.axis.remap("SS", [i0, i1])
                T.reads(z1[v_i0, v_i1])
                T.writes(compute[v_i0, v_i1])
                compute[v_i0, v_i1] = T.max(z1[v_i0, v_i1], T.float32(0.0))

    @R.function
    def main(x: R.Tensor((32, 128), dtype="float32"), w1: R.Tensor((128, 256), dtype="float32"), b1: R.Tensor((256,), dtype="float32"), w2: R.Tensor((256, 64), dtype="float32"), b2: R.Tensor((64,), dtype="float32")) -> R.Tensor((32, 64), dtype="float32"):
        R.func_attr({"relax.force_pure": True})
        cls = Module
        storage: R.Any = R.memory.alloc_storage(R.shape([32768]), 0, R.str("global"), R.dtype("float32"))
        alloc: R.Tensor((32, 256), dtype="float32") = R.memory.alloc_tensor(storage, 0, R.shape([32, 256]), R.dtype("float32"), 0)
        cls.matmul(x, w1, alloc)
        a1: R.Tensor((32, 256), dtype="float32") = alloc
        storage1: R.Any = R.memory.alloc_storage(R.shape([32768]), 0, R.str("global"), R.dtype("float32"))
        alloc1: R.Tensor((32, 256), dtype="float32") = R.memory.alloc_tensor(storage1, 0, R.shape([32, 256]), R.dtype("float32"), 0)
        cls.add(a1, b1, alloc1)
        z1: R.Tensor((32, 256), dtype="float32") = alloc1
        storage2: R.Any = R.memory.alloc_storage(R.shape([32768]), 0, R.str("global"), R.dtype("float32"))
        alloc2: R.Tensor((32, 256), dtype="float32") = R.memory.alloc_tensor(storage2, 0, R.shape([32, 256]), R.dtype("float32"), 0)
        cls.relu(z1, alloc2)
        h: R.Tensor((32, 256), dtype="float32") = alloc2
        alloc3: R.Tensor((32, 256), dtype="float32") = R.memory.alloc_tensor(storage1, 0, R.shape([32, 256]), R.dtype("float32"), 0)
        cls.add1(h, a1, alloc3)
        h2: R.Tensor((32, 256), dtype="float32") = alloc3
        alloc4: R.Tensor((32, 64), dtype="float32") = R.memory.alloc_tensor(storage2, 0, R.shape([32, 64]), R.dtype("float32"), 0)
        cls.matmul1(h2, w2, alloc4)
        a2: R.Tensor((32, 64), dtype="float32") = alloc4
        storage_1: R.Any = R.memory.alloc_storage(R.shape([8192]), 0, R.str("global"), R.dtype("uint8"))
        alloc5: R.Tensor((32, 64), dtype="float32") = R.memory.alloc_tensor(storage_1, 0, R.shape([32, 64]), R.dtype("float32"), 0)
        cls.add2(a2, b2, alloc5)
        y: R.Tensor((32, 64), dtype="float32") = alloc5
        return y