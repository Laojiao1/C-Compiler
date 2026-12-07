#include "Mini/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace {

// 改写规则：只消除 Ranked(T) -> Unranked(*) -> 同一个 Ranked(T) 的往返 tensor.cast
struct SimplifyRoundTripCastPattern: public mlir::OpRewritePattern<mlir::tensor::CastOp> {
    // C++ 子类默认不会自动继承父类的构造函数，下面这句 using 的目的是让编译器再编译器自动生成完整的转发构造函数
    // 从而继承父类构造函数，让后续的 patterns.add<SimplifyRoundTripCastPattern>(&getContext()) 可直接构造
    using OpRewritePattern<mlir::tensor::CastOp>::OpRewritePattern;
    mlir::LogicalResult matchAndRewrite(mlir::tensor::CastOp outerCast, mlir::PatternRewriter &rewriter) const override {
        // 条件 1（结构）：顺着外层 cast 的输入往上找，确认它是由内层 tensor.cast 定义的
        auto innerCast = outerCast.getSource().getDefiningOp<mlir::tensor::CastOp>();
        if(!innerCast) return mlir::failure();

        // 取出三段静态类型：起点 srcType -> 中间 midType -> 终点 dstType
        mlir::Type srcType = innerCast.getSource().getType();
        mlir::Type midType = outerCast.getSource().getType(); // 等价于 innerCast.getDest().getType()
        mlir::Type dstType = outerCast.getDest().getType();

        // 条件 2（端点）：起点和终点都必须是 RankedTensorType，且完全相等
        if(!mlir::isa<mlir::RankedTensorType>(srcType) || srcType != dstType) return mlir::failure();

        // 条件 3（中间）：中间类型必须是 UnrankedTensorType（确保没有偷偷收紧维度约束）
        if(!mlir::isa<mlir::UnrankedTensorType>(midType)) return mlir::failure();

        // 核心替换：把所有用到 outerCast 结果的地方改为直接使用原值，并移除 outerCast
        // 注意：绝不在这里手动 eraseOp(innerCast)，内层是否清理交给驱动按剩余使用者决定
        rewriter.replaceOp(outerCast, innerCast.getSource());
        return mlir::success();
    }
    
};


// 继承 PassWrapper + OperationPass<func::FuncOp>：
// 告诉 MLIR 这个 Pass 逐个作用在模块里的每个 func.func 函数上
struct MiniSimplifyCastPass: public mlir::PassWrapper<MiniSimplifyCastPass, mlir::OperationPass<mlir::func::FuncOp>> {
    // 登记该类的运行时类型 ID（MLIR 内部用它识别不同 Pass，不依赖 C++ RTTI）
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MiniSimplifyCastPass)

    // 命令行参数名：mini-opt 会自动在前面拼上 "--"，变成 --mini-simplify-cast
    llvm::StringRef getArgument() const final { return "mini-simplify-cast"; }

    // 在 mini-opt --help 中显示的一句话说明
    llvm::StringRef getDescription() const final {
        return "Simplify redundant Ranked -> Unranked -> Ranked tensor.cast";
    }

    // 7.2.2 刻意保持真正为空：不改写任何 IR，也不提前调用贪心改写驱动
    void runOnOperation() override {
        // 在这里填入 PatternRewriter 与自定义改写规则（7.2.3） 
        // getContext 拿到当前模块所属的 MILRContext，后面构造 RewritePatternSet 和 Pattern 时需要传给它
        mlir::RewritePatternSet patterns(&getContext());
        patterns.add<SimplifyRoundTripCastPattern>(&getContext());
        // getOperation() 返回当前正在处理的 func.func 函数
        // `applyPatternsAndFoldGreedily` 会把 `RewritePatternSet` 冻结成只读的 `FrozenRewritePatternSet` 来高效匹配，用 `std::move` 移交所有权避免无谓拷贝
        if(mlir::failed(mlir::applyPatternsAndFoldGreedily(getOperation(), std::move(patterns)))) {
            signalPassFailure();
        }
    }
};

}// namespace

namespace mini {

std::unique_ptr<mlir::Pass> createMiniSimplifyCastPass() {
    return std::make_unique<MiniSimplifyCastPass>();
}

// 工厂模式
void registerMiniSimplifyCastPass() {
    // 向全局注册表登记一个工厂回调：命中 --mini-simplify-cast 时由框架调用它造出 Pass 实例
    mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
        return createMiniSimplifyCastPass();
    });
}

} // mini-namespace

