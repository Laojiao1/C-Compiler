// 6. 展开生成的 BiasReluOp 方法定义
#include "Mini/IR/MiniOps.h"

// 展开 BiasReluOp 的 parse、print、访问器等全部生成实现
#define GET_OP_CLASSES
#include "Mini/IR/MiniOps.cpp.inc"

mlir::LogicalResult mini::BiasReluOp::verify() {
    // 规则 1：input、bias、result 都必须是静态形状的 RankedTensorType
    // ODS 的 AnyTensor 只保证了它们是 Tensor，但还允许动态维度 ? 或无固定秩 *
    auto inputType = mlir::dyn_cast<mlir::RankedTensorType>(getInput().getType());
    auto biasType = mlir::dyn_cast<mlir::RankedTensorType>(getBias().getType());
    auto resultType = mlir::dyn_cast<mlir::RankedTensorType>(getResult().getType());

    if (!inputType || !inputType.hasStaticShape())
        return emitOpError("requires input to be a statically shaped ranked tensor");
    if (!biasType || !biasType.hasStaticShape())
        return emitOpError("requires bias to be a statically shaped ranked tensor");
    if (!resultType || !resultType.hasStaticShape())
        return emitOpError("requires result to be a statically shaped ranked tensor");

    // 规则 2：input 必须是二维 (M x N)，bias 必须是一维 (N)
    if (inputType.getRank() != 2)
        return emitOpError("requires 2D input tensor, but got rank ")
            << inputType.getRank();
    if (biasType.getRank() != 1)
        return emitOpError("requires 1D bias tensor, but got rank ")
            << biasType.getRank();

    // 规则 3：第一版限定三者元素类型均为 f32
    if (!inputType.getElementType().isF32() ||
        !biasType.getElementType().isF32() ||
        !resultType.getElementType().isF32())
        return emitOpError("requires f32 element type for input, bias, and result");

    // 规则 4：按列广播，bias 长度必须等于 input 的第 1 维（列数 N）
    if (biasType.getDimSize(0) != inputType.getDimSize(1))
        return emitOpError("requires bias length (")
            << biasType.getDimSize(0) << ") to match input column dimension ("
            << inputType.getDimSize(1) << ")";

    // 规则 5：输出类型必须与输入类型完全一致
    if (resultType != inputType)
        return emitOpError("requires result type ")
            << resultType << " to match input type " << inputType;

    return mlir::success();
}