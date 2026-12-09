// 2. 定义 mini.bias_relu 操作
#ifndef MINI_IR_MINIOPS_TD
#define MINI_IR_MINIOPS_TD

include "Mini/IR/MiniDialect.td"

def Mini_BiasReluOp : Mini_op<"bias_relu"> {
    let summary = "Elementwise Bias-ReLU on static 2D f32 tensor";
    let description = [{
    Computes result[i, j] = max(input[i, j] + bias[j], 0) for static 2D input
    and 1D column bias. Detailed shape/rank/dtype checks are added in 7.3.2.
    }];

    // 先用较宽的 AnyTensor 约束（只要求输入输出都是 Tensor）
    // 静态形状、rank、f32 和 Bias 长度等细致检查留到后面在手写 verify() 中逐条验证
    // TableGen 会根据这三个名字自动为 C++ 类 mini::BiasReluOp 生成精准的访问器：op.getxxx()
    let arguments = (ins AnyTensor: $input, AnyTensor: $bias);
    let results = (outs AnyTensor: $result);

    // 声明式打印与解析格式，TableGen 会自动生成对应的 parse() 和 print() C++ 代码
    // 这一行规定了 IR 文本长成下面这样：%out = mini.bias_relu %a, %b : (tensor<2x3xf32>, tensor<3xf32>) -> tensor<2x3xf32>
    let assemblyFormat = "$input `,` $bias attr-dict `:` `(` type($input) `,` type($bias) `)` `->` type($result)";

    // 通知 TableGen：在生成的 BiasReluOp 类中声明 LogicalResult verify();
    // 具体函数体在 lib/IR/MiniOps.cpp 中手写实现
    let hasVerifier = 1;
}

#endif // MINI_IR_MINIOPS_TD