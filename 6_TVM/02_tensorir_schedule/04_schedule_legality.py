"""
python 04_schedule_legality.py 2>&1 | tee gemm_gpu.log"""
import tvm
from tvm import s_tir
from tvm.tirx import script as T


@T.prim_func(s_tir=True)
def two_consumers(A: T.Buffer((8,), "float32"),
                  Y: T.Buffer((8,), "float32"),
                  Z: T.Buffer((8,), "float32")):
    T.func_attr({"global_symbol": "two_consumers", "tirx.noalias": True})
    X = T.sblock_alloc_buffer((8,), "float32")
    for p in range(8):
        with T.sblock("producer"):
            v = T.axis.spatial(8, p)
            X[v] = A[v] + T.float32(1)
    for i in range(8):
        with T.sblock("consumer_y"):
            v = T.axis.spatial(8, i)
            Y[v] = X[v] * T.float32(2)
    for j in range(8):
        with T.sblock("consumer_z"):
            v = T.axis.spatial(8, j)
            Z[v] = X[v] + T.float32(3)


sch = s_tir.Schedule(tvm.IRModule({"two_consumers": two_consumers}), debug_mask="all")
p = sch.get_sblock("producer", func_name="two_consumers")
y = sch.get_sblock("consumer_y", func_name="two_consumers")
(yl,) = sch.get_loops(y)
print(sch.mod.script())
try:
    sch.compute_at(p, yl)  # consumer_z 不在 yl 下
except s_tir.ScheduleError as exc:
    print("Expected ScheduleError:", exc)
else:
    raise AssertionError("Expected the invalid schedule to be rejected")