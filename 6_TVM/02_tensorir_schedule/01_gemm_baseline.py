"""
python 01_gemm_baseline.py 2>&1 | tee gemm_baseline.log"""
import tvm
import numpy as np
from tvm.tirx import script as T

# M, N, K = 2, 4, 3
M, N, K = 32, 48, 16


@T.prim_func(s_tir=True) # 声明这是一个支持调度变换（Schedule TensorIR）的底层原语函数，开启这个标记后，编译器才能对里面的循环做拆分（split）、重排（Reorder）、绑定 GPU 线程等高级优化
def gemm(
    A: T.Buffer((M, K), "float32"), # Buffer 表示一个可以按二维下标访问的 FP32 缓冲区
    B: T.Buffer((K, N), "float32"),
    C: T.Buffer((M, N), "float32"), # C 通过参数传进来，调用者负责分配 C 的存储空间，内核把结果写进去，不需要 return 一个新张量
):
    # "tirx.noalias": True 意思是"指针无别名"，向编译器保证 A B C 三块内存区域在物理上是完全独立的，绝对不会重叠
    T.func_attr({"global_symbol": "gemm", "tirx.noalias": True})
    for i, j, k in T.grid(M, N, K): # TVMScipt 的语法糖，等价于三层循环，它不会绑定cuda线程
        with T.sblock("matmul"): # 声明一个计算块，后续做性能调优时，针对的是名为 "matual" 的 block
            vi = T.axis.spatial(M, i) # 空间轴，可以并行计算，比如把 i 和 j 分给多个 GPU 线程
            vj = T.axis.spatial(N, j)
            vk = T.axis.reduce(K, k) # 归约/求和轴，不能无脑并行，需要特殊的指令来照顾，考虑写入竞争
            # TVM 打印 IR 时可能把三条轴声明合并成：vi, vj, vk = T.axis.remap("SSR", [i, j, k])
            # 这里提前指出当前 block 读写的内存地址，为了便于编译器快速且精准的算出需要搬运多少字节的数据，无需重新分析复杂的下标表达式
            T.reads(A[vi, vk], B[vk, vj]) # 显式指定该 block 在单次执行中会读取哪块内存
            T.writes(C[vi, vj]) # 写入哪块内存
            with T.init(): # 这句话只在所有规约轴的第 0 次迭代执行一次（即 vk == 0 时）
                C[vi, vj] = T.float32(0) # 所以C无需初始化，因为每个输出元素都会在累加前被覆盖成 0，不依赖 C 原先的内容
            C[vi, vj] = C[vi, vj] + A[vi, vk] * B[vk, vj]

# 和传统的三重循环相比，之所以要这样写，是为了把矩阵乘法的“数学结构信息”完整的暴露给 TVM 编译器，
# 有了这些结构，就可以利用 Schedule 代码，对这段朴素的三重循环改成分块、向量化、多线程并行的高性能代码
# 注意，这里的 block 并不是指 CUDA block，它只是编译器内描述计算，分析依赖以及进行 Schedule 的基本单位

print(gemm.script())

rt_mod = tvm.build(gemm, target="llvm") # 针对目标硬件CPU，编译成底层的机器码，返回的是一个运行时可执行模块
dev = tvm.cpu(0)

# a_np = np.array([[1, 2, 3],
#                  [4, 5, 6]], dtype=np.float32)
# b_np = np.array([[1, 2, 3, 4],
#                  [5, 6, 7, 8],
#                  [9, 10, 11, 12]], dtype=np.float32)

rng = np.random.default_rng(0) # 伪随机种子 seed = 0
a_np = rng.uniform(-1, 1, size=(M, K)).astype(np.float32) # 在[-1, 1] 之间均匀随机抽样，生成一个形状为 [M, K] 的二维数组
b_np = rng.uniform(-1, 1, size=(K, N)).astype(np.float32)

a = tvm.runtime.tensor(a_np, device=dev)
b = tvm.runtime.tensor(b_np, device=dev)
c = tvm.runtime.empty((M, N), "float32", device=dev)

gemm_func = rt_mod["gemm"]
gemm_func(a, b, c)

result = c.numpy()
expected = a_np @ b_np
print("Result:", result)
print("Expected:", expected)

np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5) # |result-expected| <= atol + rtol*|expected|

print("Correctness: PASS")
print("Max abs error:", np.max(np.abs(result - expected)))