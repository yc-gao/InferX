#pragma once

#include <cstddef>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "inferx/utils/kernel_launcher.h"

namespace inferx {
namespace kernel {

struct Relu {
  __forceinline__ __device__ float operator()(const float& val) {
    return val > 0 ? val : 0;
  }
  __forceinline__ __device__ __half operator()(const __half& val) {
    return __hmax_nan(val, CUDART_ZERO_FP16);
  }
  __forceinline__ __device__ __half2 operator()(const __half2& val) {
    return __hmax2_nan(val, __half2(CUDART_ZERO_FP16, CUDART_ZERO_FP16));
  }
};

template <typename T>
class ReluDispatcher;

template <>
class ReluDispatcher<float> {
 public:
  void operator()(float const* x, float* y, std::size_t n,
                  cudaStream_t stream) {
    const auto elem_per_thread = 1;
    const auto block_size = 256;
    const auto elem_per_block = elem_per_thread * block_size;
    const auto grid_size = (n + elem_per_block - 1) / elem_per_block;

    utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(*this, x, y,
                                                                 n);
  }
  __forceinline__ __device__ void Execute(float const* x, float* y,
                                          std::size_t n) {
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
      return;
    }
    y[idx] = Relu()(x[idx]);
  }
};

template <>
class ReluDispatcher<__half> {
 public:
  void operator()(__half const* x, __half* y, std::size_t n,
                  cudaStream_t stream) {
    const auto elem_per_thread = 2;
    const auto block_size = 256;
    const auto elem_per_block = elem_per_thread * block_size;
    const auto grid_size = (n + elem_per_block - 1) / elem_per_block;

    utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(*this, x, y,
                                                                 n);
  }
  __forceinline__ __device__ void Execute(__half const* x, __half* y,
                                          std::size_t n) {
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((idx + 1) * 2 <= n) {
      reinterpret_cast<__half2*>(y)[idx] =
          Relu()(reinterpret_cast<__half2 const*>(x)[idx]);
    }
    if (!idx && n & 1) {
      y[n - 1] = Relu()(x[n - 1]);
    }
  }
};

}  // namespace kernel
}  // namespace inferx
