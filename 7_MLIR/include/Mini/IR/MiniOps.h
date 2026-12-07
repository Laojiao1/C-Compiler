// 4. 包装生成的 MiniOps.h.inc
#pragma once

#include "Mini/IR/MiniDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"

// 告诉生成的 .h.inc：请展开所有操作类（如 BiasReluOp）的 C++ 声明
#define GET_OP_CLASSES
#include "Mini/IR/MiniOps.h.inc"