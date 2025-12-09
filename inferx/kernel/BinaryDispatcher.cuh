#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "inferx/common/cuda.h"
#include "inferx/kernel/UnaryDispatcher.cuh"
#include "inferx/utils/kernel_launcher.h"

namespace inferx {
namespace kernel {

template <typename Op, typename T, int N = -1>
struct BinaryDispatcher;

template <typename Op, typename T>
struct BinaryDispatcher<Op, T, 1> {
  template <int N>
  struct Int {};

  void operator()(cudaStream_t stream, T const* x0, std::int64_t x0_n,
                  T const* x1, std::int64_t x1_n, T* y, std::int64_t n) {
    const auto elem_per_thread = 1;
    const auto block_size = 128;
    const auto elem_per_block = elem_per_thread * block_size;
    const auto grid_size = (n + elem_per_block - 1) / elem_per_block;

    if (x0_n == x1_n) {
      utils::kernel_launcher<<<grid_size, block_size>>>(*this, x0, x1, y, n);
    } else if (x0_n == 1) {
      utils::kernel_launcher<<<grid_size, block_size>>>(*this, x0, x1, y, n,
                                                        Int<0>{});
    } else if (x1_n == 1) {
      utils::kernel_launcher<<<grid_size, block_size>>>(*this, x0, x1, y, n,
                                                        Int<1>{});
    } else {
      throw std::runtime_error("unsupported binary operation");
    }
  }

  INFERX_DEVICE void Execute(T const* x0, T const* x1, T* y, std::int64_t n) {
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
      return;
    }
    y[idx] = Op()(x0[idx], x1[idx]);
  }

  INFERX_DEVICE void Execute(T const* x0, T const* x1, T* y, std::int64_t n,
                             Int<0>) {
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
      return;
    }
    y[idx] = Op()(x0[0], x1[idx]);
  }
  INFERX_DEVICE void Execute(T const* x0, T const* x1, T* y, std::int64_t n,
                             Int<1>) {
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
      return;
    }
    y[idx] = Op()(x0[idx], x1[0]);
  }
};

template <typename Op>
struct BinaryDispatcher<Op, __half, 1> {
  template <int N>
  struct Int {};

  void operator()(cudaStream_t stream, __half const* x0, std::int64_t x0_n,
                  __half const* x1, std::int64_t x1_n, __half* y,
                  std::int64_t n) {
    const auto elem_per_thread = 2;
    const auto block_size = 128;
    const auto elem_per_block = elem_per_thread * block_size;
    const auto grid_size = (n + elem_per_block - 1) / elem_per_block;

    if (x0_n == x1_n) {
      utils::kernel_launcher<<<grid_size, block_size>>>(*this, x0, x1, y, n);
    } else if (x0_n == 1) {
      utils::kernel_launcher<<<grid_size, block_size>>>(*this, x0, x1, y, n,
                                                        Int<0>{});
    } else if (x1_n == 1) {
      utils::kernel_launcher<<<grid_size, block_size>>>(*this, x0, x1, y, n,
                                                        Int<1>{});
    } else {
      throw std::runtime_error("unsupported binary operation");
    }
  }

  INFERX_DEVICE void Execute(__half const* x0, __half const* x1, __half* y,
                             std::int64_t n) {
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((idx + 1) * 2 <= n) {
      reinterpret_cast<__half2*>(y)[idx] =
          Op()(reinterpret_cast<__half2 const*>(x0)[idx],
               reinterpret_cast<__half2 const*>(x1)[idx]);
    }
    if (!idx && n & 1) {
      y[n - 1] = Op()(x0[n - 1], x1[n - 1]);
    }
  }

  INFERX_DEVICE void Execute(__half const* x0, __half const* x1, __half* y,
                             std::int64_t n, Int<0>) {
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    __half2 tmp(x0[0], x0[0]);
    if ((idx + 1) * 2 <= n) {
      reinterpret_cast<__half2*>(y)[idx] =
          Op()(tmp, reinterpret_cast<__half2 const*>(x1)[idx]);
    }
    if (!idx && n & 1) {
      y[n - 1] = Op()(tmp.x, x1[n - 1]);
    }
  }
  INFERX_DEVICE void Execute(__half const* x0, __half const* x1, __half* y,
                             std::int64_t n, Int<1>) {
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    __half2 tmp(x1[0], x1[0]);
    if ((idx + 1) * 2 <= n) {
      reinterpret_cast<__half2*>(y)[idx] =
          Op()(reinterpret_cast<__half2 const*>(x0)[idx], tmp);
    }
    if (!idx && n & 1) {
      y[n - 1] = Op()(x0[n - 1], tmp.x);
    }
  }
};

template <typename Op, typename T>
struct BinaryDispatcher<Op, T, -1> {
  void operator()(cudaStream_t stream, T const* x0,
                  const std::vector<std::int64_t>& x0_shape, T const* x1,
                  const std::vector<std::int64_t>& x1_shape, T* y,
                  const std::vector<std::int64_t>& y_shape) {
    if (y_shape.size() == 1 || x0_shape == x1_shape) {
      BinaryDispatcher<Op, T, 1>()(stream, x0, x0_shape[0], x1, x1_shape[0], y,
                                   y_shape[0]);
    } else {
      throw std::runtime_error("unsupported binary operation");
    }
  }
};

}  // namespace kernel
}  // namespace inferx
