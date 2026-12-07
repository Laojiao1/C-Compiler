// RUN: %mlir_tblgen -I %mlir_include -gen-op-decls %s -o %t.inc
// RUN: test -s %t.inc

// Only check the installed TableGen executable and .td include files.
// This probe intentionally defines no custom operation.
include "mlir/IR/OpBase.td"
