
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
extern "C" __global__ void __launch_bounds__(1024) add_kernel(float* __restrict__ T_add_ptr, float* __restrict__ a1_ptr, float* __restrict__ b1_ptr);
extern "C" __global__ void __launch_bounds__(1024) add1_kernel(float* __restrict__ T_add_ptr, float* __restrict__ a2_ptr, float* __restrict__ b2_ptr);
extern "C" __global__ void __launch_bounds__(1024) matmul_kernel(float* __restrict__ matmul_ptr, float* __restrict__ t1_ptr, float* __restrict__ w1_ptr);
extern "C" __global__ void __launch_bounds__(1024) matmul1_kernel(float* __restrict__ h_ptr, float* __restrict__ matmul_ptr, float* __restrict__ w2_ptr);
extern "C" __global__ void __launch_bounds__(1024) relu_kernel(float* __restrict__ compute_ptr, float* __restrict__ z1_ptr);
extern "C" __global__ void __launch_bounds__(1024) transpose_kernel(float* __restrict__ T_transpose_ptr, float* __restrict__ x_ptr);
extern "C" __global__ void __launch_bounds__(1024) transpose1_kernel(float* __restrict__ T_transpose_ptr, float* __restrict__ t0_ptr);
extern "C" __global__ void __launch_bounds__(1024) add_kernel(float* __restrict__ T_add_ptr, float* __restrict__ a1_ptr, float* __restrict__ b1_ptr) {
  int cse_v1 = ((((int)blockIdx.x) * 1024) + ((int)threadIdx.x));
  if (((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) < 9583) {
    T_add_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] = (a1_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] + b1_ptr[(((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) % 259)]);
  }
}

extern "C" __global__ void __launch_bounds__(1024) add1_kernel(float* __restrict__ T_add_ptr, float* __restrict__ a2_ptr, float* __restrict__ b2_ptr) {
  int cse_v1 = ((((int)blockIdx.x) * 1024) + ((int)threadIdx.x));
  if (((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) < 2479) {
    T_add_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] = (a2_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] + b2_ptr[(((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) % 67)]);
  }
}

extern "C" __global__ void __launch_bounds__(1024) matmul_kernel(float* __restrict__ matmul_ptr, float* __restrict__ t1_ptr, float* __restrict__ w1_ptr) {
  int cse_v1 = ((((int)blockIdx.x) * 1024) + ((int)threadIdx.x));
  if (((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) < 9583) {
    matmul_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] = 0x0p+0f/*0.000000e+00*/;
  }
  for (int ax2 = 0; ax2 < 131; ++ax2) {
    if (((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) < 9583) {
      matmul_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] = (matmul_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] + (t1_ptr[(((((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) / 259) * 131) + ax2)] * w1_ptr[((ax2 * 259) + (((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) % 259))]));
    }
  }
}

extern "C" __global__ void __launch_bounds__(1024) matmul1_kernel(float* __restrict__ h_ptr, float* __restrict__ matmul_ptr, float* __restrict__ w2_ptr) {
  int cse_v1 = ((((int)blockIdx.x) * 1024) + ((int)threadIdx.x));
  if (((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) < 2479) {
    matmul_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] = 0x0p+0f/*0.000000e+00*/;
  }
  for (int ax2 = 0; ax2 < 259; ++ax2) {
    if (((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) < 2479) {
      matmul_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] = (matmul_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] + (h_ptr[(((((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) / 67) * 259) + ax2)] * w2_ptr[((ax2 * 67) + (((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) % 67))]));
    }
  }
}

extern "C" __global__ void __launch_bounds__(1024) relu_kernel(float* __restrict__ compute_ptr, float* __restrict__ z1_ptr) {
  int cse_v1 = ((((int)blockIdx.x) * 1024) + ((int)threadIdx.x));
  if (((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) < 9583) {
    compute_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] = max(z1_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))], 0x0p+0f/*0.000000e+00*/);
  }
}

extern "C" __global__ void __launch_bounds__(1024) transpose_kernel(float* __restrict__ T_transpose_ptr, float* __restrict__ x_ptr) {
  int cse_v1 = ((((int)blockIdx.x) * 1024) + ((int)threadIdx.x));
  if (((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) < 4847) {
    T_transpose_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] = x_ptr[(((((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) % 37) * 131) + (((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) / 37))];
  }
}

extern "C" __global__ void __launch_bounds__(1024) transpose1_kernel(float* __restrict__ T_transpose_ptr, float* __restrict__ t0_ptr) {
  int cse_v1 = ((((int)blockIdx.x) * 1024) + ((int)threadIdx.x));
  if (((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) < 4847) {
    T_transpose_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] = t0_ptr[(((((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) % 131) * 37) + (((((int)blockIdx.x) * 1024) + ((int)threadIdx.x)) / 131))];
  }
}

