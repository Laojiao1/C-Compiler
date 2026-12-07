// RUN: %runner %s -e int32_main --entry-point-result=i32 | %filecheck %s
// Minimal i32 entry adapted from llvmorg-18.1.8:
// mlir/test/mlir-cpu-runner/simple.mlir

module {
  llvm.func @int32_main() -> i32 {
    %value = llvm.mlir.constant(42 : i32) : i32
    llvm.return %value : i32
  }
}

// CHECK: {{^42$}}
