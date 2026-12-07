// RUN: %not %mini_opt %s 2>&1 | %filecheck %s

module {
  func.func @bad_return() -> f32 {
    %value = arith.constant 0 : i32
    return %value : i32
  }
}

// CHECK: error:
// CHECK-SAME: doesn't match function result type
