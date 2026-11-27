
#ifdef __CUDACC_RTC__
  #include <cuda/std/cstdint>
  using cuda::std::uint8_t;
  using cuda::std::uint16_t;
  using cuda::std::uint32_t;
  using cuda::std::uint64_t;
  using cuda::std::int8_t;
  using cuda::std::int16_t;
  using cuda::std::int32_t;
  using cuda::std::int64_t;

  #include <cuda/std/type_traits>
  namespace std {
    using cuda::std::is_same;
    using cuda::std::is_same_v;
    using cuda::std::is_integral;
    using cuda::std::is_signed;
    using cuda::std::is_unsigned;
    using cuda::std::is_floating_point;
    using cuda::std::enable_if;
    using cuda::std::conditional;
  }

  // NVRTC uses asm/volatile instead of __asm__/__volatile__ (gcc extension).
  #ifndef __asm__
  #define __asm__ asm
  #endif
  #ifndef __volatile__
  #define __volatile__ volatile
  #endif
#else
  #include <cstdint>
  #include <type_traits>
  #include <cuda.h>
#endif

#if (((__CUDACC_VER_MAJOR__ == 11) && (__CUDACC_VER_MINOR__ >= 4)) || \
     (__CUDACC_VER_MAJOR__ > 11))
#define TVM_ENABLE_L2_PREFETCH 1
#else
#define TVM_ENABLE_L2_PREFETCH 0
#endif

#ifdef _WIN32
  using uint = unsigned int;
  using uchar = unsigned char;
  using ushort = unsigned short;
  using int64_t = long long;
  using uint64_t = unsigned long long;
#else
  #define uint unsigned int
  #define uchar unsigned char
  #define ushort unsigned short
#endif
// 第二层 MatMul
extern "C" __global__ void __launch_bounds__(1024) fused_matmul1_add1_kernel(float* __restrict__ h_ptr, float* __restrict__ matmul_intermediate_ptr, float* __restrict__ w2_ptr);
// 第二层 Bias
extern "C" __global__ void __launch_bounds__(1024) fused_matmul1_add1_kernel_1(float* __restrict__ T_add_intermediate_ptr, float* __restrict__ b2_ptr, float* __restrict__ matmul_intermediate_ptr);

// 第一层 MatMul
extern "C" __global__ void __launch_bounds__(1024) fused_matmul_add_relu_kernel(float* __restrict__ matmul_intermediate_ptr, float* __restrict__ w1_ptr, float* __restrict__ x_ptr);
// 第一层 Bias + ReLU
extern "C" __global__ void __launch_bounds__(1024) fused_matmul_add_relu_kernel_1(float* __restrict__ b1_ptr, float* __restrict__ compute_intermediate_ptr, float* __restrict__ matmul_intermediate_ptr);

// 第二层 MatMul
extern "C" __global__ void __launch_bounds__(1024) fused_matmul1_add1_kernel(float* __restrict__ h_ptr, float* __restrict__ matmul_intermediate_ptr, float* __restrict__ w2_ptr) {
  int cse_v1 = ((((int)blockIdx.x) * 1024) + ((int)threadIdx.x));
  if (((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) < 2479) {
    matmul_intermediate_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] = 0x0p+0f/*0.000000e+00*/;
  }
  for (int ax2 = 0; ax2 < 259; ++ax2) {
    if (((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) < 2479) {
      matmul_intermediate_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] = (matmul_intermediate_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] + (h_ptr[(((((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) / 67) * 259) + ax2)] * w2_ptr[((ax2 * 67) + (((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) % 67))]));
    }
  }
}

// 第二层 Bias
extern "C" __global__ void __launch_bounds__(1024) fused_matmul1_add1_kernel_1(float* __restrict__ T_add_intermediate_ptr, float* __restrict__ b2_ptr, float* __restrict__ matmul_intermediate_ptr) {
  int cse_v2 = ((((int)blockIdx.x) * 1024) + ((int)threadIdx.x));
  if (((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) < 2479) {
    T_add_intermediate_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] = (matmul_intermediate_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] + b2_ptr[(((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) % 67)]);
  }
}

// 第一层 MatMul
extern "C" __global__ void __launch_bounds__(1024) fused_matmul_add_relu_kernel(float* __restrict__ matmul_intermediate_ptr, float* __restrict__ w1_ptr, float* __restrict__ x_ptr) {
  int cse_v1 = ((((int)blockIdx.x) * 1024) + ((int)threadIdx.x));
  if (((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) < 9583) {
    matmul_intermediate_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] = 0x0p+0f/*0.000000e+00*/;
  }
  for (int ax2 = 0; ax2 < 131; ++ax2) {
    if (((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) < 9583) {
      matmul_intermediate_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] = (matmul_intermediate_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] + (x_ptr[(((((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) / 259) * 131) + ax2)] * w1_ptr[((ax2 * 259) + (((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) % 259))]));
    }
  }
}

// 第一层 Bias + ReLU
extern "C" __global__ void __launch_bounds__(1024) fused_matmul_add_relu_kernel_1(float* __restrict__ b1_ptr, float* __restrict__ compute_intermediate_ptr, float* __restrict__ matmul_intermediate_ptr) {
  int cse_v2 = ((((int)blockIdx.x) * 1024) + ((int)threadIdx.x));
  if (((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) < 9583) {
    compute_intermediate_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] = max((matmul_intermediate_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] + b1_ptr[(((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) % 259)]), 0x0p+0f/*0.000000e+00*/);
  }
}

