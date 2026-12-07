"""
python -u 03_trace_vm.py --bundle artifacts/regular_cuda 2>&1 | tee logs/runtime_regular_cuda.log"""
import argparse
import json
from pathlib import Path

import numpy as np
import tvm
from tvm.runtime.vm import VirtualMachine


# 递归查看模块的 imports
def module_tree(mod, depth=0):
    lines = ["  " * depth + mod.kind]
    for child in mod.imports:
        lines.extend(module_tree(child, depth + 1))
    return lines

# 在追踪日志时，绝对不能直接打印张量内容（否则会触发隐式的 GPU $\rightarrow$ CPU 数据拷贝，不仅慢而且会破坏原始内存状态）
# describe 只读取张量的元数据（Shape、Dtype、Device）——这些信息本身就保存在 CPU 端的张量描述符（DLPack DLTensor 结构体）里，零开销即可拿到
def describe(value):
    if isinstance(value, tvm.runtime.Tensor):
        return f"Tensor(shape={tuple(value.shape)}, dtype={value.dtype}, device={value.device})"
    return type(value).__name__


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    out = args.out or Path("artifacts") / f"runtime_{bundle.name}"
    out.mkdir(parents=True, exist_ok=True)

    meta = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    # 这里的 loaded 是一课树状的模块嵌套结构，同时内嵌了虚拟机字节码，Module
    loaded = tvm.runtime.load_module(str(bundle / "model.so"))
    (out / "module_tree.txt").write_text("\n".join(module_tree(loaded)), encoding="utf-8")
    (out / "vm.txt").write_text(loaded["as_text"](), encoding="utf-8") # 反汇编 VM 字节码，把编译后固化在二进制里的 Relax VM 字节码指令反汇编成人类可读的文本写入 vm.txt

    device = tvm.cpu(0) if meta["device"] == "cpu" else tvm.cuda(0)
    if not device.exist:
        raise RuntimeError(f"Device unavailable: {device}")
    vm = VirtualMachine(loaded, device)
    with np.load(bundle / "inputs.npz", allow_pickle=False) as data:
        tensors = [tvm.runtime.tensor(data[name], device=device) for name in meta["arg_names"]]

    events = []

    # 拦截与追踪运行时算子调用
    def instrument(func, name, before_run, ret_value, *call_args):
        phase = "BEFORE" if before_run else "AFTER"
        arguments = "; ".join(describe(value) for value in call_args)
        result = "" if before_run else f" -> {describe(ret_value)}"
        events.append(f"{phase} {name}({arguments}){result}")
        # 不返回 SKIP_RUN，让原调用正常执行。

    # Relax VirtualMachine 提供的执行期探针（Hook / Callback）机制，它会在 vm["main"](*tensors) 执行过程中，虚拟机每当准备调用一个底层函数（无论是内存分配内置函数 vm.builtin.*，还是编译生成的算子 Kernel fused_matmul_add_relu），都会触发两次 instrument 回调
    # 调用前（before_run=True）：记录 BEFORE 函数名(参数1; 参数2; ...)。此时 ret_value 尚未产生。
    # 调用后（before_run=False）：记录 AFTER 函数名(参数...) -> 返回值信息。
    vm.set_instrument(instrument) 
    output = vm["main"](*tensors)
    device.sync()
    actual = output.numpy()
    expected = np.load(bundle / "expected.npy", allow_pickle=False)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    (out / "vm_calls.log").write_text("\n".join(events), encoding="utf-8")
    print(f"shape={actual.shape}, max_abs_error={np.max(np.abs(actual - expected)):.3e} | PASS")
    print(f"Trace files: {out.resolve()}")


if __name__ == "__main__":
    main()