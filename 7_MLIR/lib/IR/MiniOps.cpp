// 6. 展开生成的 BiasReluOp 方法定义
#include "Mini/IR/MiniOps.h"

// 展开 BiasReluOp 的 parse、print、访问器等全部生成实现
#define GET_OP_CLASSES
#include "Mini/IR/MiniOps.cpp.inc"