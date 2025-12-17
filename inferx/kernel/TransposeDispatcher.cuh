#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>
#include <cute/tensor.hpp>

#include "inferx/common/math.cuh"
#include "inferx/kernel/UnaryDispatcher.cuh"
#include "inferx/utils/Int.h"

namespace inferx {
namespace kernel {

struct TransposeDispatcher {
  template <typename T>
  void operator()(cudaStream_t stream, T const* x, T* y,
                  std::vector<std::int64_t> shape,
                  std::vector<std::int64_t> perm) {
    if (perm.size() == 2 && perm[0] == 1 && perm[1] == 0) {
      (*this)(stream, x, y, shape[0], shape[1]);
    } else if (perm.size() == 3 && perm[0] == 0 && perm[1] == 2 &&
               perm[2] == 1) {
      (*this)(stream, x, y, shape[0], shape[1], shape[2]);
    } else {
      throw std::runtime_error("unsupport transpose kernel");
    }
  }

  template <typename T>
  void operator()(cudaStream_t stream, T const* x, T* y, std::int64_t m,
                  std::int64_t n) {
    (*this)(stream, x, y, 1, m, n);
  }

  template <typename T>
  void operator()(cudaStream_t stream, T const* x, T* y, std::int64_t b,
                  std::int64_t m, std::int64_t n) {
    if (m == 1 || n == 1) {
      UnaryDispatcher()(stream, Identity(), x, y, m * n * b);
    } else {
      auto block_tile = cute::make_shape(cute::Int<32>{}, cute::Int<32>{});

      auto tensor_x =
          cute::make_tensor(cute::make_gmem_ptr(x), cute::make_shape(n, m, b));
      auto tiled_tensor_x = cute::tiled_divide(
          tensor_x, block_tile);  // ((TileN,TileM), RestN,RestM,L,...)

      auto tensor_y =
          cute::make_tensor(cute::make_gmem_ptr(y), cute::make_shape(m, n, b));
      auto tiled_tensor_y = cute::tiled_divide(
          tensor_y,
          cute::reverse(block_tile));  // ((TileM,TileN), RestM,RestN,L,...)

      auto thread_layout =
          cute::make_layout(cute::make_shape(cute::Int<32>{}, cute::Int<1>{}));

      dim3 gridDim(cute::size<1>(tiled_tensor_x), cute::size<2>(tiled_tensor_x),
                   cute::size<3>(tiled_tensor_x));
      dim3 blockDim(size(thread_layout));
      // TODO: impl
      utils::kernel_launcher<<<gridDim, blockDim, sizeof(T) * size(block_tile),
                               stream>>>(*this, tiled_tensor_x, tiled_tensor_y,
                                         thread_layout);
    }
  }

  template <typename TensorSrc, typename TensorDst, typename ThreadLayout>
  INFERX_DEVICE void Execute(void* smem, TensorSrc const& tiled_tensor_x,
                             TensorDst& tiled_tensor_y,
                             ThreadLayout& thread_layout) {}
};

}  // namespace kernel
}  // namespace inferx
