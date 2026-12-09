// RUN: %mini_opt %s | %filecheck %s

module {
    // CHECK-LABEL: func.func @valid_2x3(
    // CHECK-SAME: %[[A:.*]]: tensor<2x3xf32>, %[[B:.*]]: tensor<3xf32>) -> tensor<2x3xf32>
    // CHECK-NEXT: %[[OUT:.*]] = mini.bias_relu %[[A]], %[[B]] : (tensor<2x3xf32>, tensor<3xf32>) -> tensor<2x3xf32>
    // CHECK-NEXT: return %[[OUT]] : tensor<2x3xf32>
    func.func @valid_2x3(%a: tensor<2x3xf32>, %b: tensor<3xf32>) -> tensor<2x3xf32> {
        %out = mini.bias_relu %a, %b : (tensor<2x3xf32>, tensor<3xf32>) -> tensor<2x3xf32>
        return %out : tensor<2x3xf32>
    }

    // CHECK-LABEL: func.func @valid_3x4(
    // CHECK-SAME: %[[A:.*]]: tensor<3x4xf32>, %[[B:.*]]: tensor<4xf32>) -> tensor<3x4xf32>
    // CHECK-NEXT: %[[OUT:.*]] = mini.bias_relu %[[A]], %[[B]] : (tensor<3x4xf32>, tensor<4xf32>) -> tensor<3x4xf32>
    // CHECK-NEXT: return %[[OUT]] : tensor<3x4xf32>
    func.func @valid_3x4(%a: tensor<3x4xf32>, %b: tensor<4xf32>) -> tensor<3x4xf32> {
        %out = mini.bias_relu %a, %b : (tensor<3x4xf32>, tensor<4xf32>) -> tensor<3x4xf32>
        return %out : tensor<3x4xf32>
    }
}