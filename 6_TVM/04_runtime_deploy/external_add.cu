/**
 *  一个基于 TVM FFI 编写的 CUDA 自定义算子，功能是实现两个一维 float32 向量在 GPU 上的并行加法（output = x + y），
 * 并将其导出为一个可被 Python（如 PyTorch、TVM、JAX 等框架通过 DLPack 零拷贝调用）直接调用的动态链接库函数
 */
#include <cuda_runtime.h>
#include <tvm/ffi/extra/c_env_api.h> // TVM FFI 环境 API（用于获取当前框架的 CUDA Stream）
#include <tvm/ffi/tvm_ffi.h> // TVM FFI 核心库（TensorView、类型检查宏、函数导出宏）
#include <algorithm>
#include <cstddef>

__global__ void vector_add_grid_stride_kernel(
    const float* x, const float* y, float* output, std::size_t n) {
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t i = index; i < n; i += stride) {
        output[i] = x[i] + y[i];
    }
}

void CheckCuda(cudaError_t status) {
    // 将 CUDA 返回的错误码转换为 TVM FFI 的异常机制（RuntimeError），
    // 如果出错，会将 CUDA 的错误信息抛回给上层调用者（例如 Python 端会收到标准的异常，而不是静默失败或直接段错误崩溃）
    TVM_FFI_CHECK(status == cudaSuccess, RuntimeError) << cudaGetErrorString(status);
}

void VectorAdd(tvm::ffi::TensorView x, tvm::ffi::TensorView y,
               tvm::ffi::TensorView output) {
    // 1. 参数合法性校验
    auto check = [](tvm::ffi::TensorView t) {
        TVM_FFI_CHECK(t.device().device_type == kDLCUDA, ValueError) << "CUDA Tensor required";
        TVM_FFI_CHECK(t.ndim() == 1 && t.is_contiguous(), ValueError) << "contiguous 1D required";
        auto dtype = t.dtype();
        TVM_FFI_CHECK(dtype.code == kDLFloat && dtype.bits == 32 && dtype.lanes == 1,
                      ValueError) << "float32 required";
    };
    check(x); check(y); check(output);

    TVM_FFI_CHECK(x.device().device_id == y.device().device_id &&
                  x.device().device_id == output.device().device_id,
                  ValueError) << "same CUDA device required";
    TVM_FFI_CHECK(x.size(0) == y.size(0) && x.size(0) == output.size(0),
                  ValueError) << "equal lengths required";

    // 2.边界处理与上下文同步
    int64_t n = x.size(0);
    if (n == 0) return;
    CheckCuda(cudaSetDevice(x.device().device_id));
    cudaStream_t stream = static_cast<cudaStream_t>(
        TVMFFIEnvGetStream(x.device().device_type, x.device().device_id)); // 从外部框架获取正在使用的流
    
    // 3. 启动 kernel：每个 block 固定 256 个线程，上限为 128 个
    int blocks = static_cast<int>(std::min<int64_t>((n + 255) / 256, 128));
    vector_add_grid_stride_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const float*>(x.data_ptr()),
        static_cast<const float*>(y.data_ptr()),
        static_cast<float*>(output.data_ptr()), static_cast<std::size_t>(n));

    CheckCuda(cudaGetLastError());
}

// 符号导出：VM FFI 提供的导出宏。它会将 C++ 函数 VectorAdd 编译并导出为名为 vector_add 的标准 C ABI 符号，并自动生成类型擦除包装器（PackedFunc）
// 编译成 .so（Linux）或 .dll（Windows）后，Python 端只需加载该库，即可直接传入 PyTorch/CuPy/TVM 的 Tensor 调用 vector_add(x, y, out)
TVM_FFI_DLL_EXPORT_TYPED_FUNC(vector_add, VectorAdd);