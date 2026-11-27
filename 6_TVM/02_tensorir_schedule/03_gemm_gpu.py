"""
python 03_gemm_gpu.py 2>&1 | tee gemm_gpu.log"""

import tvm
import numpy as np
from tvm import s_tir
from tvm.tirx import script as T

# 这里复用 gemm_schedule 中的 make_gemm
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


def schedule_gpu(gemm):
    sch = s_tir.Schedule(tvm.IRModule({"gemm": gemm}), debug_mask="all")
    block = sch.get_sblock("matmul", func_name="gemm")
    i, j, k = sch.get_loops(block)
    io, ii = sch.split(i, factors=[None, 8])
    jo, ji = sch.split(j, factors=[None, 8])
    ko, ki = sch.split(k, factors=[None, 8])

    # 先选定输出 Tile，再选定 Tile 内的一个元素
    sch.reorder(io, jo, ii, ji, ko, ki)
    bx = sch.fuse(io, jo)
    tx = sch.fuse(ii, ji)
    sch.bind(bx, "blockIdx.x") # bind 的作用是：告诉编译器这个循环不再由 CPU 串行执行，而是由对应的 GPU 硬件索引代表其迭代向量
    sch.bind(tx, "threadIdx.x")

    return sch.mod

def schedule_cached(gemm):
    sch = s_tir.Schedule(tvm.IRModule({"gemm": gemm}), debug_mask="all")
    block = sch.get_sblock("matmul", func_name="gemm")
    i, j, k = sch.get_loops(block)
    io, ii = sch.split(i, factors=[None, 8])
    jo, ji = sch.split(j, factors=[None, 8])
    ko, ki = sch.split(k, factors=[None, 8])

    # K 分段放在线程计算循环外，后面在每段开始时协作加载缓存
    sch.reorder(io, jo, ko, ii, ji, ki)
    bx = sch.fuse(io, jo) # 融合 io，jo，负责划分给单个 GPU 线程块（Block）负责的输出 Tile
    tx = sch.fuse(ii, ji) # 融合 ii，ji，负责划分给 block 中的每个线程
    sch.bind(bx, "blockIdx.x")
    sch.bind(tx, "threadIdx.x")

    # 数据流从 A/B → matmul → C 变成 A/B → matmul → C_local → C
    # 0 代表 C，local 执行缓存存储层级为 GPU 的线程局部内存（编译后通常直接映射为高速寄存器）
    # 在底层，TVM 自动申请了一块新的缓冲区 C_local，于是 matmul 的结果全部累加到缓冲区中，返回一个全新的下游计算块
    write = sch.cache_write(block, 0, "local") 

    # 因为 write 在最外层全局循环里，也就是说所有线程先把整张大矩阵算完、存在巨大无比的 C_local 里，最后再整体搬回 C，这显然不显示
    # 所以需要把这个块（消费者）放到 bx 所代表的输出 Tile 内（生产者），等该 Tile 的规约计算结束后再执行
    # 把 write 放在 bx 下面（与 tx 并列、且排在 k 循环彻底结束之后），每个线程只需要负责 1/n 个输出元素
    sch.reverse_compute_at(write, bx) 

    # 这里的 * 号代表序列解包运算符，sch.get_loops(write) 会取出 write 块外围的所有循环列表，结构大致为 [bx, tile_i, tile_j]
    # [-2:] 切片精准提取出最后两层循环 [tile_i, tile_j]（它们刚好覆盖了当前 bx 负责的这个输出 Tile 内的每一个元素）
    # 将它们 fuse 并 bind 到 threadIdx.x，确保计算 C[i, j] 的线程也是写回同一元素的线程
    wb = sch.fuse(*sch.get_loops(write)[-2:]) 

    sch.bind(wb, "threadIdx.x") # 将拍平后的写回循环 wb 绑定到硬件线程坐标 "threadIdx.x"

    print("===== Local cache =====")
    print(sch.mod.script())

    sa = sch.cache_read(block, 0, "shared") # cache_read 创建 A_shared、B_shared 的搬运块，并把 matmul 的对应读取改成读取缓存
    sb = sch.cache_read(block, 1, "shared")

    for load in [sa, sb]:
        # 把缓存生产者挪到它的消费者所需的位置，每进入一个 ko，就先准备这次计算需要的那一小块输入，再执行本段乘加
        sch.compute_at(load, ko) 
        # 单个 K 分段需要搬运一个 8×8 的子块，共 64 个元素
        # compute_at 之后，cache block 的最后两个循环分别对应子块的两个方向，fuse 将他们合并
        fused = sch.fuse(*sch.get_loops(load)[-2:]) 
        outer, thread = sch.split(fused, factors=[None, 64]) # 为了严谨：先 split 给出固定 64 个加载线程
        sch.bind(thread, "threadIdx.x") # 再 bind 确定实际线程分工

    print("===== Shared cache =====")
    print(sch.mod.script())

    # 将原来的 matmul 分成两个计算块：matmul_init 和 matmul_update，把初始化提到 ko 循环之前
    # 这样做的目的是：消除了每次 ko/ki 循环内部判断 if ko == 0 and ki == 0 的分支指令开销，让底层生成的 CUDA 内循环更紧凑高效
    sch.decompose_reduction(block, ko) 
    print("===== Decomposed reduction =====")
    print(sch.mod.script())
    return sch.mod


def test(M, N, K):
    print(f"\n===== Shape: {M}, {N}, {K} =====")
    gemm = make_gemm(M, N, K)
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_120"})
    dev = tvm.cuda(0)

    rng = np.random.default_rng(0)
    a_np = rng.uniform(-1, 1, (M, K)).astype(np.float32)
    b_np = rng.uniform(-1, 1, (K, N)).astype(np.float32)
    expected = a_np @ b_np

    for name, mod in [
        ("gpu_baseline", schedule_gpu(gemm)),
        ("gpu_cached", schedule_cached(gemm)),
    ]:
        print(f"\n===== {name} =====")
        print(mod.script())
        executable = tvm.build(mod, target=target)

        # 当前 TVM 版本可从导入的设备模块中提取 CUDA 源码
        for device_mod in executable.imports:
            print(device_mod.inspect_source())

        if not dev.exist:
            print("GPU execution: SKIPPED (CUDA runtime unavailable)")
            continue

        a = tvm.runtime.tensor(a_np, device=dev)
        b = tvm.runtime.tensor(b_np, device=dev)
        c = tvm.runtime.empty((M, N), "float32", device=dev)
        executable["gemm"](a, b, c)
        dev.sync()
        result = c.numpy()
        np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)
        print("GPU Correctness: PASS")
        print("Max abs error:", np.max(np.abs(result - expected)))


if __name__ == "__main__":
    test(32, 48, 16)
    test(35, 50, 19)
