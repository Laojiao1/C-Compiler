// 创建 PASS，并注册
#pragma once
#include <memory>

namespace mlir {
    class PASS;
}

namespace mini {
    // 创建一个自定义 tensor.cast 简化 PASS 实例
    std::unique_ptr<mlir::PASS> createMiniSimplifyCastPassSimpl();

    // 把 Pass 登记到 MLIR 全局注册表，供 mini-opt 识别 --mini-simplify-cast
    void registerMiniSimplifyCastPass();
}
