#pragma once

#include <cstdint>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "inferx/common/cuda.cuh"
#include "inferx/common/math.cuh"
#include "inferx/utils/kernel_launcher.cuh"
#include "inferx/utils/thread_fill.cuh"
#include "inferx/utils/thread_reduce.cuh"
#include "inferx/utils/warp_reduce.cuh"

namespace inferx {
namespace kernel {

template <typename F1, typename F2>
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

      auto val = F2()(utils::ThreadReduceN(
          x + idx * n, n, T{},
          [](const auto& a, const auto& b) { return a + b; }, F1{}));
      if (keepdims) {
        utils::ThreadFillN(y + idx * n, n, val);
      } else {
        y[idx] = val;
      }
    }
  };

  struct OneWarpOneLineReducer {
    static constexpr auto warp_size = 32;
    static constexpr auto block_size = 128;
    static constexpr auto line_per_block = block_size / warp_size;

    template <typename T>
    void operator()(cudaStream_t stream, T const* x, T* y, std::int64_t m,
                    std::int64_t n, bool keepdims) {
      auto grid_size = (m + line_per_block - 1) / line_per_block;
      utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(
          *this, x, y, m, n, keepdims);
    }

    template <typename T>
    INFERX_DEVICE void Execute(void*, T const* x, T* y, std::int64_t m,
                               std::int64_t n, bool keepdims) {
      auto line = blockIdx.x * line_per_block + WarpId();
      if (line >= m) {
        return;
      }

      T val = F2()(utils::WarpReduceN(
          x + line * n, n, T{}, [](auto a, auto b) { return a + b; }, F1{}));
      if (LaneId() == 0) {
        if (keepdims) {
          utils::ThreadFillN(y + line, n, val);
        } else {
          y[line] = val;
        }
      }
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

// TODO: refactor
template <typename T, typename F1 = Identity, typename F2 = Identity>
struct ReduceDispatcher {
  void operator()(cudaStream_t stream, T const* x, T* y,
                  const std::vector<std::int64_t>& shape, std::int64_t axes,
                  bool keepdims) {
    if (axes < 0) {
      axes = shape.size() + axes;
    }
    auto dim0 = std::reduce(shape.begin(), shape.begin() + axes, 1,
                            std::multiplies<>());
    auto dim1 = shape[axes];
    auto dim2 =
        std::reduce(shape.begin() + axes, shape.end(), 1, std::multiplies<>());

    if (axes == 2) {
      LastDimReducer<F1, F2>()(stream, x, y, dim0, dim1, keepdims);
    } else if (axes == 1) {
      throw std::runtime_error("unsupported mid dim reduce");
    } else {
      throw std::runtime_error("unsupported first dim reduce");
    }
  }
};

}  // namespace kernel
}  // namespace inferx
