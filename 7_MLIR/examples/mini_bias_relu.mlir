module {
    func.func @bias_relu_custom(%a: tensor<2x3xf32>, %b: tensor<3xf32>) -> tensor<2x3xf32> {
        %out = mini.bias_relu %a, %b : (tensor<2x3xf32>, tensor<3xf32>) -> tensor<2x3xf32>
        return %out : tensor<2x3xf32>
    }
}