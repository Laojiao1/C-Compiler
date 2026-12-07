import argparse
import json
from pathlib import Path
import shutil

import tvm
import tvm_ffi
from tvm.relax import script as R
from tvm.script import from_source, ir as I

# 1. 命令行参数与输出目录准备
ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=1003)
parser.add_argument("--out", type=Path)
args = parser.parse_args()
if args.n < 1:
    parser.error("this experiment requires n >= 1")
bundle = args.out or ROOT / "artifacts" / "external_add" / f"n{args.n}"
bundle.mkdir(parents=True, exist_ok=True)

# 2. 定义 TVM Relax 计算图（IRModule）
# R.call_dps_packed 是 Relax 的核心算子调用原语。在函数式计算图中，张量是不可变的；call_dps_packed 的作用是自动根据 out_ty 分配输出张量 z 的显存，然后将其作为最后一个参数传给底层 C++/CUDA 函数
# 符号名：这里声明调用的外部函数名为 "course.vector_add"（注：在上一份 .cu 代码中导出的是 vector_add，实际运行时或注册阶段通常会做命名空间前缀映射或需保持符号一致）
SCRIPT = '''@I.ir_module
class Add:
    @R.function
    def main(x: R.Tensor((N,), "float32"), y: R.Tensor((N,), "float32")) -> R.Tensor((N,), "float32"):
        z = R.call_dps_packed("course.vector_add", (x, y), out_ty=R.Tensor((N,), "float32"))
        return z
'''
# from_source 将字符串形式的 TVMScript 解析为内存中的 IRModule 对象，并将脚本里的占位符 N 替换为命令行传入的 args.n
mod = from_source(SCRIPT, extra_vars={"I": I, "R": R, "N": args.n})

# 3. 编译外部 CUDA 算子（TVM FFI）
# 调用 nvcc 和宿主编译器，将 external_add.cu 编译为独立共享库 external_add.so
external_path = tvm_ffi.cpp.build(
    "external_add",
    sources=[str(ROOT / "external_add.cu")],
    extra_cuda_cflags=["-arch=sm_120"],
    build_directory=str(ROOT / "artifacts" / "external_build"),
    output="external_add.so",
)
# 编译完成后，将生成的 .so 文件复制到打包目录 bundle 中
shutil.copy2(external_path, bundle / "external_add.so")

# 4. 编译 Relax 模型（生成虚拟机可执行文件
target = tvm.target.Target({"kind": "cuda", "arch": "sm_120"})
executable = tvm.compile(mod, target=target)
executable.export_library(str(bundle / "model.so")) # 将编译后的虚拟机字节码与宿主端胶水代码导出为 model.so

# 5. 导出调试信息与清单文件
# 00_relax.py：将解析后的 IRModule 重新序列化为可读的 TVMScript 代码（此时 N 已经被具象化为具体数字，如 1003）
(bundle / "00_relax.py").write_text(mod.script(), encoding="utf-8")
# vm.txt：导出 Relax 虚拟机的汇编/字节码文本（可以看到底层 alloc_tensor 分配显存以及 call_packed 调用外部函数的具体指令序列）
(bundle / "vm.txt").write_text(executable.as_text(), encoding="utf-8")
# manifest.json：记录本次构建的元信息（向量维度 n 和调用的外部算子符号名），供后续推理/测试脚本自动读取
(bundle / "manifest.json").write_text(
    json.dumps({"n": args.n, "symbol": "course.vector_add"}, indent=2), encoding="utf-8"
)
print(f"Bundle: {bundle}")