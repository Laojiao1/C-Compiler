#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "Mini/Transforms/Passes.h"
#include "Mini/IR/MiniDialect.h"

int main(int argc, char **argv) {
  // 这里只注册最小检查所需的操作，暂不实现任何改写规则。
  mlir::DialectRegistry registry; // 创建登记表
  // 把 arith 和 func 登记进去，只要遇到这两个类别的指令，都是合法的，允许解析
  registry.insert<
    mlir::arith::ArithDialect, 
    mlir::func::FuncDialect, 
    mlir::linalg::LinalgDialect, 
    mlir::tensor::TensorDialect,
    mini::MiniDialect
  >();
  
  // 先登记自定义 Pass，再启动 MlirOptMain 解析命令行参数（顺序不能颠倒）
  mini::registerMiniSimplifyCastPass();
  mini::registerLowerMiniToLinalgPass();

  return mlir::asMainReturnCode(
    // MlirOptMain 内部做三件事：
    // 1. 解析：打开 test/parse.mlir，顺着 registry 里的规则，把纯文本代码转换成内存里的数据结构（IR）
    // 2. 校验：文本格式对了，还要查逻辑通不通，比如要返回 f32，但函数返回了 i32
    // 3. 输出：如果前面两步都顺利通过，它就把内存里的 IR 重新打印到终端屏幕上
    mlir::MlirOptMain(argc, argv, "Mini MLIR learning tool\n", registry));
}
