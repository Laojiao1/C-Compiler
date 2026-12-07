// 以下是用 c++ 写自定义 pass 的极简模板
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace {

// 1. 规则：只管“匹配目标 Op -> 检查条件 -> 通过 rewriter 改写”
struct MyRulePattern: public mlir::OpRewritePattern<mlir::tensor::CastOp> {
    using OpRewritePattern<mlir::tensor::CastOp>::OpRewritePattern;
    mlir::LogicalResult matchAndRewrite(mlir::tensor::CastOp outerCast, mlir::PatternRewriter &rewriter) const override {

        // (1) 沿操作数向上/向下检查条件，不满足直接 return mlir::failure();
        // (2) 通过 rewriter.replaceOp / create / replaceOpWithNewOp 完成局部改写

        auto innerCast = outerCast.getSource().getDefiningOp<mlir::tensor::CastOp>();
        if(!innerCast) return mlir::failure();

        mlir::Type srcType = innerCast.getSource().getType();
        mlir::Type midType = innerCast.getDest().getType();
        mlir::Type dstType = outerCast.getDest().getType();

        if(!mlir::isa<mlir::RankedTensorType>(srcType) || srcType != dstType) return mlir::failure();

        if(!mlir::isa<mlir::UnrankedTensorType>(midType)) return mlir::failure();

        rewriter.replaceOp(outerCast, innerCast.getSource());
        return mlir::success();
    }
};

// 2. Pass 外壳：只管“命令行名字 + 把规则装进卡包 + 启动驱动”
struct MyPass : public mlir::PassWrapper<MyRulePattern, mlir::OperationPass<mlir::func::FuncOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MyPass);
    llvm::StringRef getArgument() const final {
        return "my-pass";
    }

    llvm::StringRef getDescription() const final {
        return "One-line summary";
    }

    void runOnOperation() override {
        mlir::RewritePatternSet patterns(&getContext());
        patterns.add<MyRulePattern>(&getContext());
        if(mlir::failed(mlir::applyPatternsAndFoldGreedily(getOperation(), std::move(patterns)))) {
            signalPassFailure();
        }
    }
};

}

// 3. 工厂模式，对内隐藏细节，对外暴露接口
namespace factory {

std::unique_ptr<mlir::Pass> createMyPass() {
    return std::make_unique<MyPass>();
}

void registerMyPass() {
    mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
        return createMyPass();
    });
}

}
