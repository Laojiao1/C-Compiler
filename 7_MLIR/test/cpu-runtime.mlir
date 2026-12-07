// RUN: %runner %s -e main --entry-point-result=void --shared-libs=%c_runner_utils,%runner_utils | %filecheck %s
// RUN: %not %runner %s -e main --entry-point-result=void 2>&1 | %filecheck %s --check-prefix=MISSING

module {
  llvm.func @printI64(i64)
  llvm.func @printNewline()
  llvm.func @main() {
    %value = llvm.mlir.constant(42 : i64) : i64
    llvm.call @printI64(%value) : (i64) -> ()
    llvm.call @printNewline() : () -> ()
    llvm.return
  }
}

// CHECK: {{^42$}}
// MISSING: Symbols not found
