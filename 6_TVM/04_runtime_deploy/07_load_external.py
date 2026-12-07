import argparse
import json
from pathlib import Path

import numpy as np
import tvm
import tvm_ffi
from tvm.runtime.vm import VirtualMachine

# 1. 参数解析与元数据加载
parser = argparse.ArgumentParser()
parser.add_argument("--bundle", type=Path, required=True)
# 调试开关。如果开启，跳过外部算子的加载和注册，可用于验证 Relax VM 在找不到外部算子符号时是否会正确报错
parser.add_argument("--skip-register", action="store_true") 
# 开启防御性测试，验证 C++ 端的输入校验逻辑是否生效。
parser.add_argument("--check-reject", action="store_true")
args = parser.parse_args()
bundle = args.bundle.resolve()
# 从 manifest.json 读取构建时的配置信息（向量长度 n 和目标注册符号 "course.vector_add"）
meta = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))

# 2. 动态加载并注册外部 CUDA 算子
if not args.skip_register:
    external = tvm_ffi.load_module(str(bundle / "external_add.so"))
    # 将这个函数以 meta["symbol"]（即 "course.vector_add"）为名字，注册进 TVM 的全局函数注册表（Global PackedFunc Registry）中。override=True 允许覆盖同名旧函数
    # 解耦：算子库内部叫 vector_add，而计算图里叫 course.vector_add，通过运行时的注册表实现了算子实现与计算图符号的解耦绑定
    tvm_ffi.register_global_func(meta["symbol"], external["vector_add"], override=True)

# 3. 初始化 Relax 虚拟机并执行 GPU 推理
loaded = tvm.runtime.load_module(str(bundle / "model.so"))
device = tvm.cuda(0)
vm = VirtualMachine(loaded, device)
n = meta["n"]
x = np.arange(n, dtype=np.float32)
y = np.full(n, 2, dtype=np.float32)
# 调用 vm["main"](...) 启动计算图。
# VM 在内部自动分配好输出张量 z 的显存，查表找到 "course.vector_add"，并将三个显存指针连同当前 CUDA Stream 一起传给底层 VectorAdd 核函数执行
output = vm["main"](tvm.runtime.tensor(x, device), tvm.runtime.tensor(y, device))
device.sync()

# 4. 精度与正确性校验
actual = output.numpy()
np.testing.assert_array_equal(actual, x + y)
print(f"n={n}, shape={actual.shape} | PASS")
if n == 8:
    print(actual)

# 5. 异常拦截测试（验证 C++ 端防御性检查）
if args.check_reject:
    # 构造非法输入
    host = tvm.runtime.tensor(np.ones(3, dtype=np.float32))
    try:
        # 直接调用底层 C++ 函数 external["vector_add"] 并传入 CPU 张量。
        # C++ 端的 TVM_FFI_CHECK(..., ValueError) 触发后会穿透 FFI 边界，在 Python 端直接抛出原生的 Python ValueError 异常，且错误信息中包含 "CUDA Tensor required"。
        # 如果没报错，测试脚本就会抛出 AssertionError 宣告测试失败。
        external["vector_add"](host, host, tvm.runtime.empty((3,), "float32"))
    except ValueError as error:
        assert "CUDA Tensor required" in str(error)
        print("CPU input: correctly rejected")
    else:
        raise AssertionError("CPU input was unexpectedly accepted")