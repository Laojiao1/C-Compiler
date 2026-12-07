// RUN: %mlir_opt %s | %filecheck %s
// RUN: %mini_opt %s | %filecheck %s

// %mini_opt、%s、%filecheck 都是占位符，实际运行时会替换为真实路径
// | 代表把左边程序（mini-opt）打印到屏幕上的所有文字，直接喂给右边程序（FileCheck）去检查

module {
  func.func @identity(%input: f32) -> f32 {
    return %input : f32
  }
}

// CHECK-LABEL: func.func @identity
// CHECK: return {{.*}} : f32
