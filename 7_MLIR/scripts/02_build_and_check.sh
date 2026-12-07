# 把终端要输入的命令打包起来，保证每次构建的环境和顺序绝对一致
#!/usr/bin/env bash
set -euo pipefail

stage7_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)" # 算出工程根目录的绝对路径
# 这里 if 判断的目的是，调用 01_env.sh 清除可能激活过的 conda 环境，防止里面的环境变量干扰 LLVM/MLIR
if [[ "${1:-}" != --inside-clean-env ]]; then
  # exec 的意思：用新进程直接替换当前进程，不产生多余的嵌套 shell
  exec /bin/bash "$stage7_root/scripts/01_env.sh" \
    /bin/bash "$stage7_root/scripts/02_build_and_check.sh" --inside-clean-env
fi

cd "$stage7_root"
mkdir -p "$stage7_root/artifacts"
# 利用 tee 把后面所有命令的标准输出（>）和报错信息（2>&1）一边实时打印在屏幕上，一边覆盖写入
exec > >(tee "$stage7_root/artifacts/7.0.log") 2>&1

# 1. CMake 配置并生成 build/build.ninja
# 这里的 -D 参数，可以理解成给 CMakeLists.txt 提前塞进去的变量。
# 比如这里传了 -DMLIR_DIR="$MLIR_DIR"，等会 CMakeLists.txt 里的 find_package(MLIR) 就能直接顺着这个路径找到文件
cmake -S "$stage7_root" -B "$stage7_root/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DCMAKE_MAKE_PROGRAM=/usr/bin/ninja \
  -DLLVM_DIR="$LLVM_DIR" -DMLIR_DIR="$MLIR_DIR" \
  -DPython3_EXECUTABLE=/usr/bin/python3

# 2. 让 Ninja 最多同时开 2 个任务编译代码（防止 WSL 内存爆掉）
cmake --build "$stage7_root/build" --parallel 2

# 3. 让 Ninja 执行名为 check-mini 的测试任务
cmake --build "$stage7_root/build" --target check-mini
