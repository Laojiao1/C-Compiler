// RUN: %mini_opt %s --split-input-file --verify-diagnostics

// 负例 0：非 Tensor 输入，先被 ODS 自动生成的 AnyTensor 检查拦住（不会进入手写 verify()）
func.func @bad_non_tensor(%a: f32, %b: tensor<3xf32>) -> tensor<2x3xf32> {
    // expected-error @below {{operand #0 must be tensor of any type values, but got 'f32'}}
    %out = "mini.bias_relu"(%a, %b) : (f32, tensor<3xf32>) -> tensor<2x3xf32>
    return %out : tensor<2x3xf32>
}

// -----

// 负例 1：包含动态维度 ?（违反手写规则 1：静态 Ranked）
func.func @bad_dynamic_shape(%a: tensor<?x3xf32>, %b: tensor<3xf32>) -> tensor<?x3xf32> {
    // expected-error @below {{requires input to be a statically shaped ranked tensor}}
    %out = mini.bias_relu %a, %b : (tensor<?x3xf32>, tensor<3xf32>) -> tensor<?x3xf32>
    return %out : tensor<?x3xf32>
}

// -----

// 负例 2：input 不是二维（违反手写规则 2：2D 输入）
func.func @bad_input_rank(%a: tensor<2x3x4xf32>, %b: tensor<4xf32>) -> tensor<2x3x4xf32> {
    // expected-error @below {{requires 2D input tensor, but got rank 3}}
    %out = mini.bias_relu %a, %b : (tensor<2x3x4xf32>, tensor<4xf32>) -> tensor<2x3x4xf32>
    return %out : tensor<2x3x4xf32>
}

// -----

// 负例 3：元素类型不是 f32（违反手写规则 3：f32 dtype）
func.func @bad_dtype(%a: tensor<2x3xi32>, %b: tensor<3xi32>) -> tensor<2x3xi32> {
    // expected-error @below {{requires f32 element type for input, bias, and result}}
    %out = mini.bias_relu %a, %b : (tensor<2x3xi32>, tensor<3xi32>) -> tensor<2x3xi32>
    return %out : tensor<2x3xi32>
}

// -----

// 负例 4：Bias 长度 2 与输入列数 3 不匹配（违反手写规则 4：列广播长度一致）
func.func @bad_bias_length(%a: tensor<2x3xf32>, %b: tensor<2xf32>) -> tensor<2x3xf32> {
    // expected-error @below {{requires bias length (2) to match input column dimension (3)}}
    %out = mini.bias_relu %a, %b : (tensor<2x3xf32>, tensor<2xf32>) -> tensor<2x3xf32>
    return %out : tensor<2x3xf32>
}

// -----

// 负例 5：输出类型与输入类型不一致（违反手写规则 5）
func.func @bad_result_type(%a: tensor<2x3xf32>, %b: tensor<3xf32>) -> tensor<3x2xf32> {
    // expected-error @below {{requires result type 'tensor<3x2xf32>' to match input type 'tensor<2x3xf32>'}}
    %out = mini.bias_relu %a, %b : (tensor<2x3xf32>, tensor<3xf32>) -> tensor<3x2xf32>
    return %out : tensor<3x2xf32>
}