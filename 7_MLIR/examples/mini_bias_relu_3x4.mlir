module {
  func.func @bias_relu_3x4(%a: tensor<3x4xf32>, %b: tensor<4xf32>) -> tensor<3x4xf32> {
    %out = mini.bias_relu %a, %b : (tensor<3x4xf32>, tensor<4xf32>) -> tensor<3x4xf32>
    return %out : tensor<3x4xf32>
  }

  func.func @main() {
    %a = arith.constant dense<[[-2.0, 1.0, 0.0, 3.0],
                               [ 4.0, -5.0, 2.0, -1.0],
                               [ 0.0, 2.0, -3.0, 1.0]]> : tensor<3x4xf32>
    %b = arith.constant dense<[1.0, 2.0, -1.0, 0.0]> : tensor<4xf32>
    %result = func.call @bias_relu_3x4(%a, %b) : (tensor<3x4xf32>, tensor<4xf32>) -> tensor<3x4xf32>
    %printable = tensor.cast %result : tensor<3x4xf32> to tensor<*xf32>
    func.call @printMemrefF32(%printable) : (tensor<*xf32>) -> ()
    return
  }

  func.func private @printMemrefF32(tensor<*xf32>) attributes {llvm.emit_c_interface}
}