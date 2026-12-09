cmake_minimum_required(VERSION 3.20)
# 1. 声明工程和 C++ 编译要求
project(MiniMLIR LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17) # C++17
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON) # 生成 build/compile_commands.json 给 vscode 防止爆红
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin") # 最终造出来的可执行程序统一放进 build/bin/ 目录下

# 2. 找到系统里 MLIR 18.1.8 的头文件和静态库清单
find_package(MLIR REQUIRED CONFIG) # 去脚本传来的 MLIR_DIR 中读取 MLIRConfig.cmake，拿到系统里 MLIR 头文件和库文件的位置信息，并找到 LLVM。CONFIG 表示读取软件包安装好的配置文件
if(NOT LLVM_PACKAGE_VERSION VERSION_EQUAL "18.1.8")
  message(FATAL_ERROR "This learning project requires LLVM/MLIR 18.1.8")
endif()
message(STATUS "MLIR config: ${MLIR_DIR}")
message(STATUS "LLVM config: ${LLVM_DIR}")

# 3. 载入配套的构建规则
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}") # 一些 .cmake 辅助脚本
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

# 给后续目标统一加上和 LLVM 18 一致的编译开关（如 -fno-exceptions 等）
add_definitions(${LLVM_DEFINITIONS})

# 3.1 用 TableGen/ODS 从源码 .td 生成 .inc（统一输出到 build/include/Mini/IR/）
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/include/Mini/IR")

set(LLVM_TARGET_DEFINITIONS include/Mini/IR/MiniDialect.td)
mlir_tablegen(include/Mini/IR/MiniDialect.h.inc -gen-dialect-decls -dialect=mini
  EXTRA_INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" ${MLIR_INCLUDE_DIRS})
mlir_tablegen(include/Mini/IR/MiniDialect.cpp.inc -gen-dialect-defs -dialect=mini
  EXTRA_INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" ${MLIR_INCLUDE_DIRS})

set(LLVM_TARGET_DEFINITIONS include/Mini/IR/MiniOps.td)
mlir_tablegen(include/Mini/IR/MiniOps.h.inc -gen-op-decls
  EXTRA_INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" ${MLIR_INCLUDE_DIRS})
mlir_tablegen(include/Mini/IR/MiniOps.cpp.inc -gen-op-defs
  EXTRA_INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" ${MLIR_INCLUDE_DIRS})

# 把上述 4 个 .inc 的生成动作打包成一个自定义构建目标 MiniOpsIncGen
add_public_tablegen_target(MiniOpsIncGen)

# 3.2 把自定义 MiniDialect 编译成静态库
add_library(MiniDialect STATIC
  lib/IR/MiniDialect.cpp
  lib/IR/MiniOps.cpp)
# 强制构建顺序：必须先跑完 MiniOpsIncGen 生成 4 个 .inc，才能编译 MiniDialect 的 .cpp
add_dependencies(MiniDialect MiniOpsIncGen)
# 头文件搜索路径同时包含源码 include（手写 .h）和构建目录 build/include（生成的 .inc）
target_include_directories(MiniDialect PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_BINARY_DIR}/include")
target_include_directories(MiniDialect SYSTEM PRIVATE
  ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
llvm_update_compile_flags(MiniDialect)
target_link_libraries(MiniDialect PUBLIC
  MLIRIR)

# 3.5 把自定义 Pass 编译成静态库，按职责与命令行外壳拆分
# 定义一个名为 MiniTransforms 的构建目标，并指定为静态库类型，在 Linux/macOS 下最终生成 libMiniTransforms.a，Windows 下为 MiniTransforms.lib）。以后如果再写新的 Pass，只需往这个列表里继续追加 .cpp 文件即可
add_library(MiniTransforms STATIC 
  lib/Transforms/SimplifyCastPass.cpp
  lib/Transforms/LowerMiniToLinalgPass.cpp
  )
add_dependencies(MiniTransforms MiniOpsIncGen)
# 配置头文件搜索路径，指向项目头文件根目录，指定为 PUBLIC，任何链接了 MiniTransforms 的下游目标（如 mini-opt）会自动继承这个搜索路径
target_include_directories(MiniTransforms PUBLIC 
  "${CMAKE_CURRENT_SOURCE_DIR}/include")
# 这些头文件仅供 MiniTransforms 内部编译使用，不向外传递
target_include_directories(MiniTransforms SYSTEM PRIVATE 
  ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
llvm_update_compile_flags(MiniTransforms) # 这是 LLVM 官方 CMake 模块提供的一个辅助宏，用来解决报错兼容性问题
target_link_libraries(MiniTransforms PUBLIC # 链接依赖的 MLIR 核心库
  MLIRPass 
  MLIRFuncDialect 
  MLIRTensorDialect 
  MLIRTransformUtils 
  MiniDialect 
  MLIRArithDialect 
  MLIRLinalgDialect
)

# 4. 让 mini-opt 从一个名字变成可构建目标
# 先接通已有操作的解析入口，后续 Pass 和自定义操作加入同一工程。
add_executable(mini-opt tools/mini-opt/mini-opt.cpp)
add_dependencies(mini-opt MiniOpsIncGen)
target_include_directories(mini-opt SYSTEM PRIVATE
  ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
llvm_update_compile_flags(mini-opt)

# 告诉 G++，链接时把 MLIROptLib（命令行驱动框架）、MLIRArithDialect（算术操作库）、MLIRFuncDialect（函数操作库）... 等拼接进 mini-opt 中
target_link_libraries(mini-opt PRIVATE
  MiniDialect
  MiniTransforms
  MLIROptLib 
  MLIRArithDialect 
  MLIRFuncDialect 
  MLIRLinalgDialect 
  MLIRTensorDialect
)
  

# 5. 测试框架
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(MINI_LLVM_ROOT "/usr/lib/llvm-18")
set(MINI_LIT "${MINI_LLVM_ROOT}/build/utils/lit/lit.py") # 找到 Python3 解释器和系统自带的测试框架脚本 lit.py
if(NOT EXISTS "${MINI_LIT}")
  message(FATAL_ERROR "Missing packaged lit entry: ${MINI_LIT}")
endif()
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/test")
configure_file(test/lit.site.cfg.py.in
  "${CMAKE_BINARY_DIR}/test/lit.site.cfg.py" @ONLY) # 替换真实路径
# 在 Ninja 里登记一个名为 check-mini 的自定义任务。
# DEPENDS mini-opt 规定了：在跑测试之前，必须确保 mini-opt 已经最新编译完成；然后用 Python 启动 lit.py 去跑 build/test 里的所有测试
add_custom_target(check-mini
  COMMAND "${Python3_EXECUTABLE}" "${MINI_LIT}"
          -v "${CMAKE_BINARY_DIR}/test"
  DEPENDS mini-opt
  USES_TERMINAL)
