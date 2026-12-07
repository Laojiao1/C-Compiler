#!/usr/bin/env bash
set -euo pipefail

stage7_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "${1:-}" != --inside-clean-env ]]; then
  exec /bin/bash "$stage7_root/scripts/01_env.sh" \
    /bin/bash "$stage7_root/scripts/03_run_cpu.sh" --inside-clean-env "$@"
fi
shift
cd "$stage7_root"
stage7_input="${1:-$stage7_root/examples/bias_relu.mlir}"
stage7_output="$stage7_root/build/7.1"
mkdir -p "$stage7_output"


# 1. 缓冲区化 + 内存释放 + 循环展开
mlir-opt "$stage7_input" \
  --pass-pipeline='builtin.module(func.func(canonicalize,cse),one-shot-bufferize{bufferize-function-boundaries})' \
  | mlir-opt \
    --pass-pipeline='builtin.module(buffer-deallocation-pipeline,convert-bufferization-to-memref,func.func(convert-vector-to-scf,lower-affine,convert-linalg-to-loops))' \
    -o "$stage7_output/bias_relu_owned.mlir"

# 2. 降级到 LLVM Dialect
mlir-opt "$stage7_output/bias_relu_owned.mlir" \
  --pass-pipeline='builtin.module(func.func(canonicalize,convert-scf-to-cf),convert-vector-to-llvm,expand-strided-metadata,lower-affine,convert-arith-to-llvm,finalize-memref-to-llvm,convert-func-to-llvm,reconcile-unrealized-casts)' \
  -o "$stage7_output/bias_relu_llvm.mlir"

# 3. 翻译为标准 LLVM IR
mlir-translate --mlir-to-llvmir "$stage7_output/bias_relu_llvm.mlir" \
  -o "$stage7_output/bias_relu.ll"

# 4. JIT 编译并在 CPU 上执行
mlir-cpu-runner "$stage7_output/bias_relu_llvm.mlir" \
  -e main --entry-point-result=void \
  --shared-libs=/usr/lib/llvm-18/lib/libmlir_runner_utils.so,/usr/lib/llvm-18/lib/libmlir_c_runner_utils.so \
  | tee "$stage7_output/bias_relu_result.txt"
