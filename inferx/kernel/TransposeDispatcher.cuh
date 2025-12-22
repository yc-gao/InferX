#pragma once

#include <cstdint>
#include <vector>

#include <cuda_runtime.h>
#include <cute/tensor.hpp>

#include "inferx/common/math.cuh"
#include "inferx/kernel/UnaryDispatcher.cuh"
#include "inferx/utils/Int.h"
#include "inferx/utils/cute.cuh"

namespace inferx {
namespace kernel {

struct MatrixTransposeDispatcher {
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
      constexpr auto tile_size = std::max(32ul, 32 * 4 / sizeof(T));
      auto block_tile =
          cute::make_shape(cute::Int<tile_size>{}, cute::Int<tile_size>{});

      auto tensor_x =
          cute::make_tensor(cute::make_gmem_ptr(x), cute::make_shape(n, m, b));
      auto tiled_tensor_x = cute::tiled_divide(
          tensor_x, block_tile);  // ((TileN, TileM), RestN,RestM,L,...)
      auto tiled_tensor_x_mask = cute::tiled_divide(
          utils::make_coord_mask(cute::make_shape(n, m, b)), block_tile);

      auto tensor_y =
          cute::make_tensor(cute::make_gmem_ptr(y), cute::make_shape(m, n, b));
      auto tiled_tensor_y = cute::tiled_divide(
          tensor_y, block_tile);  // ((TileM, TileN), RestM,RestN,L,...)
      auto tiled_tensor_y_mask = cute::tiled_divide(
          utils::make_coord_mask(cute::make_shape(m, n, b)), block_tile);

      auto thread_layout =
          cute::make_layout(cute::make_shape(cute::Int<32>{}, cute::Int<1>{}));

      dim3 gridDim(cute::size<1>(tiled_tensor_x), cute::size<2>(tiled_tensor_x),
                   cute::size<3>(tiled_tensor_x));
      dim3 blockDim(size(thread_layout));
      utils::kernel_launcher<<<gridDim, blockDim, sizeof(T) * size(block_tile),
                               stream>>>(*this, tiled_tensor_x,
                                         tiled_tensor_x_mask, tiled_tensor_y,
                                         tiled_tensor_y_mask, thread_layout);
    }
  }

  template <typename TensorSrc, typename TensorSrcMask, typename TensorDst,
            typename TensorDstMask, typename ThreadLayout>
  INFERX_DEVICE void Execute(void* smem, TensorSrc const& tiled_tensor_x,
                             TensorSrcMask& tiled_tensor_x_mask,
                             TensorDst& tiled_tensor_y,
                             TensorDstMask& tiled_tensor_y_mask,
                             ThreadLayout& thread_layout) {
    {
      auto block_tensor_x_mask = tiled_tensor_x_mask(
          cute::make_coord(cute::_, cute::_), blockIdx.x, blockIdx.y,
          blockIdx.z);  // block tile: (32, 32)
      auto thread_tensor_x_mask =
          cute::local_partition(block_tensor_x_mask, thread_layout,
                                threadIdx.x);  // thread tile: (1, 32)

      auto block_tensor_x = tiled_tensor_x(cute::make_coord(cute::_, cute::_),
                                           blockIdx.x, blockIdx.y,
                                           blockIdx.z);  // block tile: (32, 32)
      auto thread_tensor_x =
          cute::local_partition(block_tensor_x, thread_layout,
                                threadIdx.x);  // thread tile: (1, 32)

      auto tensor_smem = cute::make_tensor(
          cute::make_smem_ptr(
              reinterpret_cast<typename TensorSrc::value_type*>(smem)),
          cute::composition(
              cute::Swizzle<5, 0>{},
              cute::make_layout(block_tensor_x.shape(), cute::LayoutRight{})));
      auto thread_tensor_smem =
          cute::local_partition(tensor_smem, thread_layout,
                                threadIdx.x);  // thread tile: (1, 32)

      auto tensor_tmp = cute::make_tensor_like(thread_tensor_x);
      if (cute::reduce(thread_tensor_x_mask, true,
                       [](auto a, auto b) { return a && b; })) {
        cute::copy(thread_tensor_x, tensor_tmp);
      } else {
        cute::copy_if(thread_tensor_x_mask, thread_tensor_x, tensor_tmp);
      }
      cute::copy(tensor_tmp, thread_tensor_smem);
      __syncthreads();
    }
    {
      auto block_tensor_y_mask = tiled_tensor_y_mask(
          cute::make_coord(cute::_, cute::_), blockIdx.y, blockIdx.x,
          blockIdx.z);  // block tile: (32, 32)
      auto thread_tensor_y_mask =
          cute::local_partition(block_tensor_y_mask, thread_layout,
                                threadIdx.x);  // thread tile: (1, 32)

      auto block_tensor_y = tiled_tensor_y(cute::make_coord(cute::_, cute::_),
                                           blockIdx.y, blockIdx.x,
                                           blockIdx.z);  // block tile: (32, 32)
      auto thread_tensor_y =
          cute::local_partition(block_tensor_y, thread_layout,
                                threadIdx.x);  // thread tile: (1, 32)

      auto tensor_smem = cute::make_tensor(
          cute::make_smem_ptr(
              reinterpret_cast<typename TensorSrc::value_type*>(smem)),
          cute::composition(cute::Swizzle<5, 0>{},
                            cute::make_layout(block_tensor_y.shape())));
      auto thread_tensor_smem =
          cute::local_partition(tensor_smem, thread_layout,
                                threadIdx.x);  // thread tile: (1, 32)

      auto tensor_tmp = cute::make_tensor_like(thread_tensor_smem);
      cute::copy(thread_tensor_smem, tensor_tmp);
      if (cute::reduce(thread_tensor_y_mask, true,
                       [](auto a, auto b) { return a && b; })) {
        cute::copy(tensor_tmp, thread_tensor_y);
      } else {
        cute::copy_if(thread_tensor_y_mask, tensor_tmp, thread_tensor_y);
      }
    }
  }
};

struct TransposeDispatcher {
  template <typename T>
  bool operator()(cudaStream_t stream, T const* x, T* y,
                  std::vector<std::int64_t> shape,
                  std::vector<std::int64_t> perm) {
    // N, C, H, W
    // 0, 2, 3, 1
    for (int i = 1, e = perm.size(); i < e;) {
      if (perm[i] == perm[i - 1] + 1) {
        shape[perm[i - 1]] *= shape[perm[i]];
        shape.erase(shape.begin() + perm[i]);
        perm.erase(perm.begin() + i);
        --e;
      } else {
        ++i;
      }
    }
    if (perm.size() == 2 && perm[0] == 1 && perm[1] == 0) {
      // matrix transpose
      MatrixTransposeDispatcher()(stream, x, y, shape[0], shape[1]);
      return true;
    } else if (perm.size() == 3 && perm[0] == 0 && perm[1] == 2 &&
               perm[2] == 1) {
      // batched matrix transpose
      MatrixTransposeDispatcher()(stream, x, y, shape[0], shape[1], shape[2]);
      return true;
    } else {
      return false;
    }
  }
};

}  // namespace kernel
}  // namespace inferx
