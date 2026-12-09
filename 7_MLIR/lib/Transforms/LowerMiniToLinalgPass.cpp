#include "Mini/IR/MiniDialect.h"
#include "Mini/IR/MiniOps.h"
#include "Mini/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/DialectConversion.h"

// 转换规则
namespace {

struct BiasReluToLinalgPattern : public mlir::OpConversionPattern<mini::BiasReluOp> {
    using OpConversionPattern<mini::BiasReluOp>::OpConversionPattern;

    mlir::LogicalResult matchAndRewrite(mini::BiasReluOp op, OpAdaptor adaptor, mlir::ConversionPatternRewriter &rewriter) const override {
        mlir::Location loc = op.getLoc();
        // 7.3.2 的 verify() 已保证 input 是静态二维 f32 RankedTensorType
        // 这里直接从操作类型读出实际的 (M, N)，不写死 2x3
        auto inputType = mlir::cast<mlir::RankedTensorType>(op.getInput().getType());

        // 1. 生成 ReLU 用的 f32 零标量常量：%cst = arith.constant 0.0 : f32
        // loc 用于记录这条新指令对应的源码调试位置信息，是所有 MLIR 操作创建(create)时的强制第一个参数
        mlir::Value zero = rewriter.create<mlir::arith::ConstantOp> (
            loc, rewriter.getF32FloatAttr(0.0f)
        );

        // 2. 按输入实际静态形状 (M x N) 构造未初始化目的张量：%0 = tensor.empty() : tensor<MxNxf32>
        mlir::Value init = rewriter.create<mlir::tensor::EmptyOp>(
            loc, inputType.getShape(), inputType.getElementType()
        );

        // 3. 构造与 7.1 完全一致的 3 条索引映射：
        //    input -> (d0, d1)
        //    bias  -> (d1)        （只保留列维 d1 = 按列广播）
        //    out   -> (d0, d1)
        mlir::AffineMap identity2D = rewriter.getMultiDimIdentityMap(2);

        mlir::AffineMap colBroadcast = mlir::AffineMap::get(
            /*dimCount=*/2, /*symbolCount=*/0, rewriter.getAffineDimExpr(1), rewriter.getContext()
        );

        llvm::SmallVector<mlir::AffineMap, 3> indexingMaps = {
            identity2D, colBroadcast, identity2D
        };

        // 两个逻辑迭代维度都是 parallel（逐元素独立计算，无归约依赖）
        llvm::SmallVector<mlir::utils::IteratorType, 2> iteratorTypes = {
            mlir::utils::IteratorType::parallel,
            mlir::utils::IteratorType::parallel
        };

        // 4. 构造 linalg.generic，并用 Lambda 往内部 Region 写入标量计算模板
        auto genericOp = rewriter.create<mlir::linalg::GenericOp>(
            loc,
            /*resultTensorTypes=*/mlir::TypeRange{inputType},
            /*inputs=*/mlir::ValueRange{adaptor.getInput(), adaptor.getBias()},
            /*outputs=*/mlir::ValueRange{init},
            indexingMaps, iteratorTypes,
            [&](mlir::OpBuilder &nestedBuilder, mlir::Location nestedLoc, mlir::ValueRange blockArgs) {
                // blockArgs[0] = a[i, j], blockArgs[1] = b[j], blockArgs[2] = 旧输出(不使用)
                mlir::Value sum = nestedBuilder.create<mlir::arith::AddFOp>(
                    nestedLoc, blockArgs[0], blockArgs[1]
                );
                mlir::Value relu = nestedBuilder.create<mlir::arith::MaximumFOp>(
                    nestedLoc, sum, zero
                );
                nestedBuilder.create<mlir::linalg::YieldOp>(nestedLoc, relu);
            }
        );

        // 5. 用 linalg.generic 产出的结果张量替换原 mini.bias_relu
        rewriter.replaceOp(op, genericOp.getResult(0));
        return mlir::success();
    }
};

struct LowerMiniToLinalgPass : public mlir::PassWrapper<LowerMiniToLinalgPass, mlir::OperationPass<mlir::ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerMiniToLinalgPass)

    llvm::StringRef getArgument() const final { 
        return "mini-lower-to-linalg"; 
    }

    llvm::StringRef getDescription() const final {
        return "Lower mini.bias_relu to arith, tensor, and linalg operations";
    }

    // 提前声明转换产物会用到的方言，确保输入文件不含这些方言时框架也能提前加载
    void getDependentDialects(mlir::DialectRegistry &registry) const override {
        registry.insert<mlir::arith::ArithDialect, mlir::linalg::LinalgDialect, mlir::tensor::TensorDialect>();
    }

    void runOnOperation() override {
        mlir::MLIRContext *context = &getContext();
        mlir::ConversionTarget target(*context);

        // 明确规定：转换后绝不能残留任何 mini.* 操作
        target.addIllegalDialect<mini::MiniDialect>();
        
        // 明确规定：外层 builtin.module 及目标标准方言全部合法
        target.addLegalOp<mlir::ModuleOp>();

        // 明确规定：声明目标标准方言合法
        target.addLegalDialect<mlir::arith::ArithDialect, mlir::func::FuncDialect,
            mlir::linalg::LinalgDialect,
            mlir::tensor::TensorDialect>();

        mlir::RewritePatternSet patterns(context);
        patterns.add<BiasReluToLinalgPattern>(context);

        // applyFullConversion：要求整个模块内所有操作都满足 target 合法性
        if (mlir::failed(mlir::applyFullConversion(getOperation(), target, std::move(patterns)))) {
            signalPassFailure();
        }
    }
};

} // namespace

namespace mini {

std::unique_ptr<mlir::Pass> createLowerMiniToLinalgPass() {
    return std::make_unique<LowerMiniToLinalgPass>();
}

void registerLowerMiniToLinalgPass() {
    mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
        return createLowerMiniToLinalgPass();
    });
}

} // namespace mini