import os
import shlex

import lit.formats

config.name = "MiniMLIR-environment"
config.test_format = lit.formats.ShTest(execute_external=True)
config.suffixes = [".mlir", ".td"]
config.excludes = ["Inputs"]
config.test_source_root = os.path.join(config.mini_source_root, "test")
config.test_exec_root = os.path.join(config.mini_build_root, "test")

llvm_bin = os.path.join(config.mini_llvm_root, "bin")
llvm_lib = os.path.join(config.mini_llvm_root, "lib")
config.environment["PATH"] = llvm_bin + ":/usr/bin:/bin"
config.environment["TMPDIR"] = os.path.join(config.mini_build_root, "test")

tools = {
    "%mini_opt": os.path.join(config.mini_build_root, "bin", "mini-opt"),
    "%mlir_opt": os.path.join(llvm_bin, "mlir-opt"),
    "%mlir_tblgen": os.path.join(llvm_bin, "mlir-tblgen"),
    "%mlir_include": os.path.join(config.mini_llvm_root, "include"),
    "%runner": os.path.join(llvm_bin, "mlir-cpu-runner"),
    "%filecheck": os.path.join(llvm_bin, "FileCheck"),
    "%not": os.path.join(llvm_bin, "not"),
    "%c_runner_utils": os.path.join(llvm_lib, "libmlir_c_runner_utils.so"),
    "%runner_utils": os.path.join(llvm_lib, "libmlir_runner_utils.so"),
}
for token, path in tools.items():
    config.substitutions.append((token, shlex.quote(path)))
