// RUN: %mini_opt --mini-lower-to-linalg %s | %filecheck %s

// CHECK-DAG: #[[ID_MAP:.*]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG: #[[COL_MAP:.*]] = affine_map<(d0, d1) -> (d1)>

module {
  // CHECK-LABEL: func.func @lower_2x3(
  // CHECK-SAME: %[[A:.*]]: tensor<2x3xf32>, %[[B:.*]]: tensor<3xf32>) -> tensor<2x3xf32>
  // CHECK-NOT: mini.bias_relu
  // CHECK-NEXT: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
  // CHECK-NEXT: %[[INIT:.*]] = tensor.empty() : tensor<2x3xf32>
  // CHECK-NEXT: %[[RES:.*]] = linalg.generic {indexing_maps = [#[[ID_MAP]], #[[COL_MAP]], #[[ID_MAP]]], iterator_types = ["parallel", "parallel"]} ins(%[[A]], %[[B]] : tensor<2x3xf32>, tensor<3xf32>) outs(%[[INIT]] : tensor<2x3xf32>) {
  // CHECK-NEXT: ^bb0(%[[AE:.*]]: f32, %[[BE:.*]]: f32, %[[OLD:.*]]: f32):
  // CHECK-NEXT:   %[[SUM:.*]] = arith.addf %[[AE]], %[[BE]] : f32
  // CHECK-NEXT:   %[[RELU:.*]] = arith.maximumf %[[SUM]], %[[ZERO]] : f32
  // CHECK-NEXT:   linalg.yield %[[RELU]] : f32
  // CHECK-NEXT: } -> tensor<2x3xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2x3xf32>
  func.func @lower_2x3(%a: tensor<2x3xf32>, %b: tensor<3xf32>) -> tensor<2x3xf32> {
    %out = mini.bias_relu %a, %b : (tensor<2x3xf32>, tensor<3xf32>) -> tensor<2x3xf32>
    return %out : tensor<2x3xf32>
  }

  // CHECK-LABEL: func.func @lower_3x4(
  // CHECK-SAME: %[[A:.*]]: tensor<3x4xf32>, %[[B:.*]]: tensor<4xf32>) -> tensor<3x4xf32>
  // CHECK-NOT: mini.bias_relu
  // CHECK-NEXT: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
  // CHECK-NEXT: %[[INIT:.*]] = tensor.empty() : tensor<3x4xf32>
  // CHECK-NEXT: %[[RES:.*]] = linalg.generic {indexing_maps = [#[[ID_MAP]], #[[COL_MAP]], #[[ID_MAP]]], iterator_types = ["parallel", "parallel"]} ins(%[[A]], %[[B]] : tensor<3x4xf32>, tensor<4xf32>) outs(%[[INIT]] : tensor<3x4xf32>) {
  // CHECK-NEXT: ^bb0(%[[AE:.*]]: f32, %[[BE:.*]]: f32, %[[OLD:.*]]: f32):
  // CHECK-NEXT:   %[[SUM:.*]] = arith.addf %[[AE]], %[[BE]] : f32
  // CHECK-NEXT:   %[[RELU:.*]] = arith.maximumf %[[SUM]], %[[ZERO]] : f32
  // CHECK-NEXT:   linalg.yield %[[RELU]] : f32
  // CHECK-NEXT: } -> tensor<3x4xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<3x4xf32>
  func.func @lower_3x4(%a: tensor<3x4xf32>, %b: tensor<4xf32>) -> tensor<3x4xf32> {
    %out = mini.bias_relu %a, %b : (tensor<3x4xf32>, tensor<4xf32>) -> tensor<3x4xf32>
    return %out : tensor<3x4xf32>
  }
}