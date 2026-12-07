"""
编译端
python -u 01_export_mlp.py --device cpu --case tiny 2>&1 | tee logs/export_tiny_cpu.log
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import tvm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "03_relax_graph"))
mlp = importlib.import_module("01_mlp_lowering")
ARG_NAMES = ("x", "w1", "b1", "w2", "b2")


def main():
    # ----- 第一步：取得原始案例，并保存调用所需要的数据 -----
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--case", choices=tuple(mlp.CASES), default="tiny")
    args = parser.parse_args()

    bundle = ROOT / "artifacts" / f"{args.case}_{args.device}"
    bundle.mkdir(parents=True, exist_ok=True)
    mod = mlp.make_mlp(*mlp.CASES[args.case])
    values = mlp.make_inputs(args.case) # 返回了一个 5 个 NumPy 数组的元组
    expected = mlp.numpy_mlp(*values)
    # 将测试输入数据和预期参考输出保存到磁盘文件中（供后续 TVM 编译出的模型在部署或验证时直接加载使用，确保输入和基准对齐）
    # zip 表示配对，比如 [("x", arr_x), ("w1", arr_w1), ...]
    # **将字典解包为关键词参数，变成 key=value 的形式
    # savez 将多个 numpy 数组打包存进同一个 .npz 压缩归档文件中（本质是一个包含了多个 .npy 文件的 zip 包）
    # save 将单个 numpy 数组存为二进制文件
    np.savez(bundle / "inputs.npz", **dict(zip(ARG_NAMES, values)))  # 读取的时候直接通过传入的 ARG_NAMES 读取即可
    np.save(bundle / "expected.npy", expected) # 读取的之后直接 load 即可，它会返回数组本身

    # 编译模型，导出动态库，生成构建清单以及打印性能指标
    start = time.perf_counter()
    executable, _ = mlp.build_mlp(mod, args.device, bundle / "ir") # 这里返回的是一个 executable，可以理解成一个已经编译好，但还没打包成文件，也没绑定具体显卡实例的“半成品”可运行包，它包含 Relax VM 字节码（负责整个计算图的执行逻辑控制）和底层设备代码模块
    build_ms = (time.perf_counter() - start) * 1e3

    # ----- 第二步：导出程序，记录构建边界 -----
    start = time.perf_counter()
    executable.export_library(str(bundle / "model.so"))
    export_ms = (time.perf_counter() - start) * 1e3

    # 元数据清单
    manifest = {
        "case": args.case,
        "device": args.device,
        "target": "llvm" if args.device == "cpu" else "cuda -arch=sm_120",
        "dimensions": list(mlp.CASES[args.case]),
        "arg_names": list(ARG_NAMES),
        "shapes": [list(value.shape) for value in values],
        "dtypes": [str(value.dtype) for value in values],
        "output_shape": list(expected.shape),
        "tvm_version": tvm.__version__,
        "tvm_python_path": tvm.__file__,
        "export_pid": os.getpid(),
        "build_ms": build_ms,
        "export_ms": export_ms,
    }
    (bundle / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"export_pid={os.getpid()}")
    print(f"build_ms={build_ms:.3f}, export_ms={export_ms:.3f}")
    print(f"model_bytes={(bundle / 'model.so').stat().st_size}")
    print(f"Bundle: {bundle}")


if __name__ == "__main__":
    main()