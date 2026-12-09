// 1. 定义 mini 方言
#ifndef MINI_IR_MINIDIALECT_TD
#define MINI_IR_MINIDIALECT_TD

include "mlir/IR/OpBase.td" // 引入 MLIR 官方提供的 `Dialect`、`Op`、`AnyTensor` 等基础定义

// 类比 c++：声明一个叫 Mini_Dialect 的方言类
def Mini_Dialect : Dialect {
    // IR 文本里的方言前缀：写出来就是 mini.xxx
    let name = "mini";
    let summary = "A minimal learning dialect for Stage 7";
    let description = [{
    Minimal dialect defining custom tensor operations such as mini.bias_relu.
    }];
    
    // 生成的 C++ 类放在 ::mini 命名空间下（与 7.2 的 namespace mini 保持一致）
    let cppNamespace = "::mini";
}

// 定义本方言所有操作的公共基类模板，减少后续重复写 Mini_Dialect
// 相当于定义一个抽象基类模板，后面每定义一个新操作只需要写 Mini_op<"操作名">，就会自动归属到 Mini_Dialect 下
class Mini_op<string mnemonic, list<Trait> traits=[]> : Op<Mini_Dialect, mnemonic, traits>;

#endif // MINI_IR_MINIDIALECT_TD