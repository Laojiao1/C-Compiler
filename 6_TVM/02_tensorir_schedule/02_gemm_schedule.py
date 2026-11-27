"""
python 02_gemm_schedule.py 2>&1 | tee gemm_schedule.log"""

import tvm
import numpy as np
from tvm import s_tir
from tvm.tirx import script as T


def make_gemm(M, N, K):
    @T.prim_func(s_tir=True)
    def gemm(
        A: T.Buffer((M, K), "float32"),
        B: T.Buffer((K, N), "float32"),
        C: T.Buffer((M, N), "float32"),
    ):
        T.func_attr({"global_symbol": "gemm", "tirx.noalias": True})
        for i, j, k in T.grid(M, N, K):
            with T.sblock("matmul"):
                vi, vj, vk = T.axis.remap("SSR", [i, j, k])
                T.reads(A[vi, vk], B[vk, vj])
                T.writes(C[vi, vj])
                with T.init():
                    C[vi, vj] = T.float32(0)
                C[vi, vj] = C[vi, vj] + A[vi, vk] * B[vk, vj]
    return gemm


def schedule_gemm(gemm):
    # s_tir 的作用是通过 Schedule 调度器，对底层算子进行安全，无损的程序变换
    sch = s_tir.Schedule(tvm.IRModule({"gemm": gemm}), debug_mask="all") # debug_mask="all"意思是打开调度过程的额外内部监查，便于学习和排查
    block = sch.get_sblock("matmul", func_name="gemm") # 先找到名为 matmul 的计算块
    i, j, k = sch.get_loops(block) # 提取三个循环参数
    print("\n===== Original =====")
    print(sch.mod.script())

    # 各节的调度代码：
    # split 分块
    io, ii = sch.split(i, factors=[None, 8]) # i = io * 8 + ii
    jo, ji = sch.split(j, factors=[None, 8]) # j = jo * 8 + ji
    ko, ki = sch.split(k, factors=[None, 4]) # k = ko * 4 + ki
    print("\n===== Split =====")
    print(sch.mod.script()) # 打印 TensorIR 代码

    # reorder：从 io → ii → jo → ji → ko → ki 变为 io → jo → ko → ii → ji → ki
    sch.reorder(io, jo, ko, ii, ji, ki)
    print("\n===== Reorder =====")
    print(sch.mod.script())

    tile = sch.fuse(io, jo)
    print("\n===== Fuse =====")
    print(sch.mod.script())
    return sch.mod


def test(M, N, K):
    print(f"\n===== Shape: M={M}, N={N}, K={K} =====")
    gemm = make_gemm(M, N, K)
    scheduled = schedule_gemm(gemm)

    rng = np.random.default_rng(0)
    a_np = rng.uniform(-1, 1, (M, K)).astype(np.float32)
    b_np = rng.uniform(-1, 1, (K, N)).astype(np.float32)
    expected = a_np @ b_np
    dev = tvm.cpu(0)
    a = tvm.runtime.tensor(a_np, device=dev)
    b = tvm.runtime.tensor(b_np, device=dev)

    for name, mod in [("Baseline", gemm), ("Scheduled", scheduled)]:
        # 分别编译原始和调度后的 IR，使用完全相同的输入。
        executable = tvm.build(mod, target="llvm")
        c = tvm.runtime.empty((M, N), "float32", device=dev)
        executable["gemm"](a, b, c)
        result = c.numpy()
        np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)
        print(name, "Correctness: PASS")
        print("Max abs error:", np.max(np.abs(result - expected)))


if __name__ == "__main__":
    test(32, 48, 16)  # 刚好整除 Tile
    test(35, 50, 19)  # 三个维度都存在尾块
