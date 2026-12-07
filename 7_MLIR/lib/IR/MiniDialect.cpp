// 5. 实现 MiniDialect::initialize()，登记操作列表
#include "Mini/IR/MiniDialect.h"
#include "Mini/IR/MiniOps.h"

// 展开 TableGen 生成的 MiniDialect 构造/析构函数与 TypeID 定义
#include "Mini/IR/MiniDialect.cpp.inc"

void mini::MiniDialect::initialize() {
    // 把 MiniOps.td 中生成的全部操作类（目前只有 BiasReluOp）注册到 MiniDialect 下
    addOperations<
        #define GET_OP_LIST
        #include "Mini/IR/MiniOps.cpp.inc"
    >();
}