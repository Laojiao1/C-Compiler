module {
    func.func @bias_relu_custom(%a: tensor<2x3xf32>, %b: tensor<3xf32>) -> tensor<2x3xf32> {
        %out = mini.bias_relu %a, %b : (tensor<2x3xf32>, tensor<3xf32>) -> tensor<2x3xf32>
        return %out : tensor<2x3xf32>
    }

    func.func @main() {
        %a = arith.constant dense<[[-3.0, 0.0, 2.0], [4.0, -5.0, 1.0]]> : tensor<2x3xf32>
        %b = arith.constant dense<[1.0, -2.0, 3.0]> : tensor<3xf32>
        %result = func.call @bias_relu_custom(%a, %b) : (tensor<2x3xf32>, tensor<3xf32>) -> tensor<2x3xf32>
        %printable = tensor.cast %result : tensor<2x3xf32> to tensor<*xf32>
        func.call @printMemrefF32(%printable) : (tensor<*xf32>) -> ()
        return
    }

    func.func private @printMemrefF32(tensor<*xf32>) attributes {llvm.emit_c_interface}
}