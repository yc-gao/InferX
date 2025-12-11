#pragma once

#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "inferx/common/cuda.cuh"
#include "inferx/kernel/UnaryDispatcher.cuh"
#include "inferx/utils/kernel_launcher.cuh"

namespace inferx {
namespace kernel {

template <typename Op, typename A = void, typename B = void, typename C = void,
          int N = -1>
struct BinaryDispatcher;

template <typename Op, typename A, typename B, typename C>
struct BinaryDispatcher<Op, A, B, C, 1> {
  template <int N>
  struct Int {};

  void operator()(cudaStream_t stream, A const* x0, std::int64_t x0_n,
                  B const* x1, std::int64_t x1_n, C* y, std::int64_t n) {
    const auto elem_per_thread = 1;
    const auto block_size = 128;
    const auto elem_per_block = elem_per_thread * block_size;
    const auto grid_size = (n + elem_per_block - 1) / elem_per_block;

    if (x0_n == x1_n) {
      utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(*this, x0,
                                                                   x1, y, n);
    } else if (x0_n == 1) {
      utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(
          *this, x0, x1, y, n, Int<0>{});
    } else if (x1_n == 1) {
      utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(
          *this, x0, x1, y, n, Int<1>{});
    } else {
      throw std::runtime_error("unsupported binary operation");
    }
  }

  INFERX_DEVICE void Execute(void*, A const* x0, B const* x1, C* y,
                             std::int64_t n) {
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
      return;
    }
    y[idx] = Op()(x0[idx], x1[idx]);
  }

  INFERX_DEVICE void Execute(void*, A const* x0, B const* x1, C* y,
                             std::int64_t n, Int<0>) {
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
      return;
    }
    y[idx] = Op()(x0[0], x1[idx]);
  }
  INFERX_DEVICE void Execute(void*, A const* x0, B const* x1, C* y,
                             std::int64_t n, Int<1>) {
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
      return;
    }
    y[idx] = Op()(x0[idx], x1[0]);
  }
};

template <typename Op>
struct BinaryDispatcher<Op, __half, __half, __half, 1> {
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
      utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(*this, x0,
                                                                   x1, y, n);
    } else if (x0_n == 1) {
      utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(
          *this, x0, x1, y, n, Int<0>{});
    } else if (x1_n == 1) {
      utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(
          *this, x0, x1, y, n, Int<1>{});
    } else {
      throw std::runtime_error("unsupported binary operation");
    }
  }

  INFERX_DEVICE void Execute(void*, __half const* x0, __half const* x1,
                             __half* y, std::int64_t n) {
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

  INFERX_DEVICE void Execute(void*, __half const* x0, __half const* x1,
                             __half* y, std::int64_t n, Int<0>) {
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
  INFERX_DEVICE void Execute(void*, __half const* x0, __half const* x1,
                             __half* y, std::int64_t n, Int<1>) {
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

template <typename Op>
struct BinaryDispatcher<Op, bool, bool, bool, 1> {
  static constexpr auto elem_per_thread = 4;
  static constexpr auto block_size = 128;
  static constexpr auto elem_per_block = elem_per_thread * block_size;

  void operator()(cudaStream_t stream, bool const* x0, std::int64_t x0_n,
                  bool const* x1, std::int64_t x1_n, bool* y, std::int64_t n) {
    const auto grid_size = (n + elem_per_block - 1) / elem_per_block;

    utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(*this, x0, x1,
                                                                 y, n);
  }

  INFERX_DEVICE void Execute(void*, bool const* x0, bool const* x1, bool* y,
                             std::int64_t n) {
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((idx + 1) * elem_per_thread <= n) {
      auto a = reinterpret_cast<char4 const*>(x0)[idx];
      auto b = reinterpret_cast<char4 const*>(x1)[idx];
      char4 c;
      c.x = a.x && b.x;
      c.y = a.y && b.y;
      c.z = a.z && b.z;
      c.w = a.w && b.w;

      reinterpret_cast<char4*>(y)[idx] = c;
    }
    auto offset = n / elem_per_thread * elem_per_thread;
    if (!idx) {
#pragma unroll
      for (int i = 0; i < elem_per_thread && offset + i < n; i++) {
        y[offset + i] = x0[offset + i] && x1[offset + i];
      }
    }
  }
};

template <typename Op>
struct BinaryDispatcher<Op, void, void, void, -1> {
  template <typename A, typename B, typename C>
  void operator()(cudaStream_t stream, A const* x0,
                  const std::vector<std::int64_t>& x0_shape, B const* x1,
                  const std::vector<std::int64_t>& x1_shape, C* y,
                  const std::vector<std::int64_t>& y_shape) {
    if (y_shape.size() == 1) {
      BinaryDispatcher<Op, A, B, C, 1>()(stream, x0, x0_shape[0], x1,
                                         x1_shape[0], y, y_shape[0]);
    } else if (x0_shape == x1_shape) {
      auto size =
          std::reduce(y_shape.begin(), y_shape.end(), 1, std::multiplies<>());
      BinaryDispatcher<Op, A, B, C, 1>()(stream, x0, size, x1, size, y, size);
    } else {
      throw std::runtime_error("unsupported binary operation");
    }
  }
};

}  // namespace kernel
}  // namespace inferx
