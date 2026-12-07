#!/usr/bin/env bash
set -euo pipefail

stage7_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
stage7_cmake="$stage7_root/.tools/cmake-3.28.6-linux-x86_64/bin"
test -x "$stage7_cmake/cmake"
mkdir -p "$stage7_root/build/tmp"

if [[ $# -eq 0 ]]; then
  printf 'MLIR 18.1.8 shell: %s\nUse exit to return to the previous shell.\n' "$stage7_root"
  set -- /bin/bash --noprofile --norc
fi

# 新进程选择固定工具路径，不写入 .bashrc，也不改动 Conda 环境。
exec env -u LD_LIBRARY_PATH -u LD_PRELOAD -u PYTHONPATH -u PYTHONHOME \
  -u CMAKE_PREFIX_PATH -u CMAKE_TOOLCHAIN_FILE -u BASH_ENV \
  -u CFLAGS -u CXXFLAGS -u LDFLAGS -u CPATH -u LIBRARY_PATH \
  -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u PKG_CONFIG_PATH \
  PATH="$stage7_cmake:/usr/lib/llvm-18/bin:/usr/bin:/bin:/usr/sbin:/sbin" \
  CC=/usr/bin/gcc CXX=/usr/bin/g++ PYTHONNOUSERSITE=1 \
  LLVM_DIR=/usr/lib/llvm-18/lib/cmake/llvm \
  MLIR_DIR=/usr/lib/llvm-18/lib/cmake/mlir \
  TMPDIR="$stage7_root/build/tmp" MINI_MLIR_ROOT="$stage7_root" \
  "$@"
