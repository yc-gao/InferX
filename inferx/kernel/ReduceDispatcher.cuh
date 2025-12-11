#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cute/algorithm/tensor_reduce.hpp>
#include <cute/tensor.hpp>

#include "inferx/common/cuda.cuh"
#include "inferx/common/math.cuh"
#include "inferx/utils/kernel_launcher.cuh"

namespace inferx {
namespace kernel {

struct LastDimReducer {
  struct OneThreadOneLineReducer {
    template <int N>
    struct Int {};

    template <typename T>
    void operator()(cudaStream_t stream, T const* x, T* y, std::int64_t m,
                    std::int64_t n, bool keepdims) {
      auto block_size = 128;
      auto grid_size = (m + block_size - 1) / block_size;

      if (n == 1) {
        utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(
            *this, x, y, m, Int<1>{}, keepdims);
      } else if (n == 2) {
        utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(
            *this, x, y, m, Int<2>{}, keepdims);
      } else if (n == 3) {
        utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(
            *this, x, y, m, Int<3>{}, keepdims);
      } else if (n == 4) {
        utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(
            *this, x, y, m, Int<4>{}, keepdims);
      } else if (n == 5) {
        utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(
            *this, x, y, m, Int<5>{}, keepdims);
      } else if (n == 6) {
        utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(
            *this, x, y, m, Int<6>{}, keepdims);
      } else if (n == 7) {
        utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(
            *this, x, y, m, Int<7>{}, keepdims);
      } else {
        throw std::runtime_error("unsupported reduce");
      }
    }

    template <typename Engine, typename Layout, typename T>
    INFERX_DEVICE auto ThreadReduce(const cute::Tensor<Engine, Layout>& tensor,
                                    T init) {
      return cute::reduce(tensor, init);
    }

    template <typename Engine, typename Layout>
    INFERX_DEVICE auto ThreadReduce(const cute::Tensor<Engine, Layout>& tensor,
                                    __half init) {
      static_assert(cute::is_static<Layout>::value, "expected static tensor");
      static_assert(Layout::rank == 1, "expected rank-1 tensor");

      if constexpr (cute::is_constant<1, decltype(size(tensor) %
                                                  cute::Int<2>{})>::value) {
        return cute::reduce(tensor, init);
      } else {
        auto new_tensor = cute::recast<__half2>(tensor);
        auto val = ThreadReduce(new_tensor, __half2(init, init));
        return val.x + val.y + init;
      }
    }

    template <typename T, int N>
    INFERX_DEVICE void Execute(void*, T const* x, T* y, std::int64_t m, Int<N>,
                               bool keepdims) {
      auto idx = threadIdx.x + blockIdx.x * blockDim.x;
      if (idx >= m) {
        return;
      }

      auto tensor_x = cute::make_tensor(
          cute::make_gmem_ptr(x),
          cute::make_layout(cute::make_shape(cute::Int<N>{}, m)));
      auto val = ThreadReduce(tensor_x(cute::_, idx), T{});

      if (keepdims) {
        auto tensor_y = cute::make_tensor(
            cute::make_gmem_ptr(y),
            cute::make_layout(cute::make_shape(cute::Int<N>{}, m)));
        cute::fill(tensor_y(cute::_, idx), val);
      } else {
        auto tensor_y = cute::make_tensor(
            cute::make_gmem_ptr(y), cute::make_layout(cute::make_shape(m)));
        tensor_y(idx) = val;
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
