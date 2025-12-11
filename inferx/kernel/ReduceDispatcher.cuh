#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "inferx/common/cuda.cuh"
#include "inferx/common/math.cuh"
#include "inferx/utils/kernel_launcher.cuh"
#include "inferx/utils/thread_fill.cuh"
#include "inferx/utils/thread_reduce.cuh"

namespace inferx {
namespace kernel {

struct LastDimReducer {
  struct OneThreadOneLineReducer {
    template <typename T>
    void operator()(cudaStream_t stream, T const* x, T* y, std::int64_t m,
                    std::int64_t n, bool keepdims) {
      auto block_size = 128;
      auto grid_size = (m + block_size - 1) / block_size;

      utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(
          *this, x, y, m, n, keepdims);
    }

    template <typename T>
    INFERX_DEVICE void Execute(void*, T const* x, T* y, std::int64_t m,
                               std::int64_t n, bool keepdims) {
      auto idx = threadIdx.x + blockIdx.x * blockDim.x;
      if (idx >= m) {
        return;
      }

      auto val = utils::ThreadReduceN(
          x + idx * n, n, T{},
          [](const auto& a, const auto& b) { return a + b; });
      if (keepdims) {
        utils::ThreadFillN(y + idx * n, n, val);
      } else {
        y[idx] = val;
      }
    }
  };

  struct OneWarpOneLineReducer {
    template <typename T>
    void operator()(cudaStream_t stream, T const* x, T* y, std::int64_t m,
                    std::int64_t n, bool keepdims) {
      auto block_size = 128;
      auto line_per_block = block_size / 32;
      auto grid_size = (m + line_per_block - 1) / line_per_block;
      utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(
          *this, x, y, m, n, keepdims);
    }

    template <typename T>
    INFERX_DEVICE void Execute(void*, T const* x, T* y, std::int64_t m,
                               std::int64_t n, bool keepdims) {
      // TODO: impl
    }
  };

  template <typename T>
  void operator()(cudaStream_t stream, T const* x, T* y, std::int64_t m,
                  std::int64_t n, bool keepdims) {
    if (n < 8) {
      OneThreadOneLineReducer()(stream, x, y, m, n, keepdims);
    } else if (n < 8 * 32) {
      OneWarpOneLineReducer()(stream, x, y, m, n, keepdims);
    } else {
      throw std::runtime_error("unsupported mid dim reduce");
    }
  }
};

template <typename T>
struct ReduceDispatcher {
  void operator()(cudaStream_t stream, T const* x, T* y,
                  std::array<std::int64_t, 3> shape, std::int64_t axes,
                  bool keepdims) {
    if (axes == 0) {
      throw std::runtime_error("unsupported first dim reduce");
    } else if (axes == 2) {
      LastDimReducer()(stream, x, y, shape[0] * shape[1], shape[2], keepdims);
    } else {
      throw std::runtime_error("unsupported mid dim reduce");
    }
  }
};

}  // namespace kernel
}  // namespace inferx
