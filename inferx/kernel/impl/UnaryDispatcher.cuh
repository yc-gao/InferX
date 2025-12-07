#pragma once

#include <array>
#include <cstddef>
#include <type_traits>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "inferx/utils/kernel_launcher.h"

namespace inferx {
namespace kernel {

template <typename T, int N>
struct packed_type {
  using type = std::array<T, N>;
};

template <>
struct packed_type<float, 2> {
  using type = float2;
};

template <>
struct packed_type<int, 2> {
  using type = int2;
};

template <typename Op, typename In, typename Out>
class UnaryDispatcher {
 public:
  void operator()(In const* x, Out* y, std::size_t n, cudaStream_t stream) {
    const auto elem_per_thread = 1;
    const auto block_size = 128;
    const auto elem_per_block = elem_per_thread * block_size;
    const auto grid_size = (n + elem_per_block - 1) / elem_per_block;

    utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(*this, x, y,
                                                                 n);
  }
  __forceinline__ __device__ void Execute(In const* x, Out* y, std::size_t n) {
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
      return;
    }
    y[idx] = Op()(x[idx]);
  }
};

template <typename Op>
class UnaryDispatcher<Op, __half, __half> {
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

template <typename Op, typename In>
class UnaryDispatcher<Op, In, __half> {
 public:
  void operator()(In const* x, __half* y, std::size_t n, cudaStream_t stream) {
    const auto elem_per_thread = 2;
    const auto block_size = 128;
    const auto elem_per_block = elem_per_thread * block_size;
    const auto grid_size = (n + elem_per_block - 1) / elem_per_block;

    utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(*this, x, y,
                                                                 n);
  }
  __forceinline__ __device__ void Execute(In const* x, __half* y,
                                          std::size_t n) {
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((idx + 1) * 2 <= n) {
      reinterpret_cast<__half2*>(y)[idx] = Op()(
          reinterpret_cast<typename packed_type<In, 2>::type const*>(x)[idx]);
    }
    if (!idx && n & 1) {
      y[n - 1] = Op()(x[n - 1]);
    }
  }
};

template <typename Op, typename Out>
class UnaryDispatcher<Op, __half, Out> {
 public:
  void operator()(__half const* x, Out* y, std::size_t n, cudaStream_t stream) {
    const auto elem_per_thread = 2;
    const auto block_size = 128;
    const auto elem_per_block = elem_per_thread * block_size;
    const auto grid_size = (n + elem_per_block - 1) / elem_per_block;

    utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(*this, x, y,
                                                                 n);
  }
  __forceinline__ __device__ void Execute(__half const* x, Out* y,
                                          std::size_t n) {
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((idx + 1) * 2 <= n) {
      reinterpret_cast<typename packed_type<Out, 2>::type*>(y)[idx] =
          Op()(reinterpret_cast<__half2 const*>(x)[idx]);
    }
    if (!idx && n & 1) {
      y[n - 1] = Op()(x[n - 1]);
    }
  }
};

}  // namespace kernel
}  // namespace inferx
