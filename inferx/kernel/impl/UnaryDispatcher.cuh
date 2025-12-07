#pragma once

#include <cstddef>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "inferx/utils/kernel_launcher.h"

namespace inferx {
namespace kernel {

template <typename T, typename Op>
class UnaryDispatcher;

template <typename Op>
class UnaryDispatcher<float, Op> {
 public:
  void operator()(float const* x, float* y, std::size_t n,
                  cudaStream_t stream) {
    const auto elem_per_thread = 1;
    const auto block_size = 128;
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
    y[idx] = Op()(x[idx]);
  }
};

template <typename Op>
class UnaryDispatcher<__half, Op> {
 public:
  void operator()(__half const* x, __half* y, std::size_t n,
                  cudaStream_t stream) {
    const auto elem_per_thread = 2;
    const auto block_size = 128;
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
          Op()(reinterpret_cast<__half2 const*>(x)[idx]);
    }
    if (!idx && n & 1) {
      y[n - 1] = Op()(x[n - 1]);
    }
  }
};

}  // namespace kernel
}  // namespace inferx
