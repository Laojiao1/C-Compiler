// 创建 PASS，并注册
#pragma once
#include <memory>

namespace mlir {
    class Pass;
}

namespace mini {

    // 7.2：消除冗余往返 tensor.cast
    // 创建一个自定义 tensor.cast 简化 PASS 实例
    std::unique_ptr<mlir::Pass> createMiniSimplifyCastPassSimpl();
    // 把 Pass 登记到 MLIR 全局注册表，供 mini-opt 识别 --mini-simplify-cast
    void registerMiniSimplifyCastPass();

    // 7.3：将 mini.bias_relu 降级为 arith / tensor / linalg 标准操作
    std::unique_ptr<mlir::Pass> createLowerMiniToLinalgPass();
    void registerLowerMiniToLinalgPass();

}   // namespace mini
