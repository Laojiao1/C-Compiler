"""
python -u 04_memory_trace.py --bundle artifacts/regular_cuda 2>&1 | tee logs/memory_regular_cuda.log
python -u 04_memory_trace.py --bundle artifacts/boundary_cuda 2>&1 | tee logs/memory_boundary_cuda.log"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import tvm
from tvm.runtime.vm import VirtualMachine


def snapshot(tensor):
    shape = tuple(int(v) for v in tensor.shape)
    dtype = str(tensor.dtype)
    return {
        "shape": shape,
        "strides": tuple(int(v) for v in tensor.strides),
        "dtype": dtype,
        "device": str(tensor.device),
        "logical_bytes": math.prod(shape) * np.dtype(dtype).itemsize,
        "data_ptr": hex(tensor.data_ptr()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    out = Path("artifacts") / f"memory_{bundle.name}"
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    device = tvm.cpu(0) if meta["device"] == "cpu" else tvm.cuda(0)
    if not device.exist:
        raise RuntimeError(f"Device unavailable: {device}")
    loaded = tvm.runtime.load_module(str(bundle / "model.so"))
    (out / "vm.txt").write_text(loaded["as_text"](), encoding="utf-8")
    vm = VirtualMachine(loaded, device)
    with np.load(bundle / "inputs.npz", allow_pickle=False) as data:
        tensors = [tvm.runtime.tensor(data[n], device=device) for n in meta["arg_names"]]
    input_info = dict(zip(meta["arg_names"], map(snapshot, tensors)))

    requests = []
    tensor_allocs = []
    calls = []
    watched = {"matmul", "add", "relu", "matmul1", "add1"}

    def instrument(func, name, before_run, ret_value, *call_args):
        if before_run and name == "vm.builtin.alloc_storage":
            requests.append({
                "shape": tuple(int(v) for v in call_args[1]),
                "dtype_hint": str(call_args[3]),
                "scope": str(call_args[4]),
            })
        if not before_run and name == "vm.builtin.alloc_tensor":
            tensor_allocs.append({
                "offset_bytes": int(call_args[1]),
                "tensor": snapshot(ret_value),
            })
        if before_run and name in watched:
            calls.append({"name": name, "args": [snapshot(t) for t in call_args]})

    vm.set_instrument(instrument)
    output = vm["main"](*tensors)
    device.sync()
    actual = output.numpy()
    expected = np.load(bundle / "expected.npy", allow_pickle=False)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)

    report = {
        "inputs": input_info,
        "storage_requests": requests,
        "tensor_allocations": tensor_allocs,
        "calls": calls,
        "output": snapshot(output),
    }
    (out / "memory.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for call in calls:
        result = call["args"][-1]
        print(call["name"], "output", result["shape"], result["data_ptr"])
    print(f"Report: {out.resolve()} | PASS")


if __name__ == "__main__":
    main()