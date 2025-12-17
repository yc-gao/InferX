#pragma once

#include <cstdint>

#include <cuda_runtime.h>
#include <cute/tensor.hpp>

#include "inferx/common/math.cuh"
#include "inferx/kernel/UnaryDispatcher.cuh"

namespace inferx {
namespace kernel {

// TODO: impl
struct TransposeDispatcher {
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
      auto block_tile = cute::make_shape(cute::Int<4 * 32 / sizeof(T)>{},
                                         cute::Int<4 * 32 / sizeof(T)>{});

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
      utils::kernel_launcher<<<gridDim, blockDim, sizeof(T) * size(block_tile),
                               stream>>>(*this, tiled_tensor_x, tiled_tensor_y,
                                         thread_layout);
    }
  }

  template <typename TensorSrc, typename TensorDst, typename ThreadLayout>
  INFERX_DEVICE void Execute(void* smem, TensorSrc const& tiled_tensor_x,
                             TensorDst& tiled_tensor_y,
                             ThreadLayout& thread_layout) {
    {
      auto block_tensor_x = tiled_tensor_x(cute::make_coord(cute::_, cute::_),
                                           blockIdx.x, blockIdx.y, blockIdx.z);
      auto thread_tensor_x =
          cute::local_partition(block_tensor_x, thread_layout, threadIdx.x);

      auto tensor_smem = cute::make_tensor(
          cute::make_smem_ptr(
              reinterpret_cast<typename TensorSrc::value_type*>(smem)),
          cute::composition(cute::Swizzle<5, 1>{},
                            cute::make_layout(block_tensor_x.shape())));
      auto thread_tensor_smem =
          cute::local_partition(tensor_smem, thread_layout, threadIdx.x);

      cute::copy(thread_tensor_x, thread_tensor_smem);

      // if (cute::thread0()) {
      //   cute::print("block_tensor_x: ");
      //   cute::print(block_tensor_x);
      //   cute::print('\n');
      //   cute::print("thread_tensor_x: ");
      //   cute::print(thread_tensor_x);
      //   cute::print('\n');
      //   cute::print("tensor_smem: ");
      //   cute::print(tensor_smem);
      //   cute::print('\n');
      //   cute::print("thread_tensor_smem: ");
      //   cute::print(thread_tensor_smem);
      //   cute::print('\n');
      // }
    }
    __syncthreads();
    {
      auto block_tensor_y = tiled_tensor_y(cute::make_coord(cute::_, cute::_),
                                           blockIdx.y, blockIdx.x, blockIdx.z);
      auto thread_tensor_y =
          cute::local_partition(block_tensor_y, thread_layout, threadIdx.x);

      auto tensor_smem = cute::make_tensor(
          cute::make_smem_ptr(
              reinterpret_cast<typename TensorSrc::value_type*>(smem)),
          cute::composition(
              cute::Swizzle<5, 1>{},
              cute::make_layout(block_tensor_y.shape(), cute::LayoutRight{})));
      auto thread_tensor_smem =
          cute::local_partition(tensor_smem, thread_layout, threadIdx.x);

      cute::copy(thread_tensor_smem, thread_tensor_y);

      // if (cute::thread0()) {
      //   cute::print("block_tensor_y: ");
      //   cute::print(block_tensor_y);
      //   cute::print('\n');
      //   cute::print("thread_tensor_y: ");
      //   cute::print(thread_tensor_y);
      //   cute::print('\n');
      //   cute::print("tensor_smem: ");
      //   cute::print(tensor_smem);
      //   cute::print('\n');
      //   cute::print("thread_tensor_smem: ");
      //   cute::print(thread_tensor_smem);
      //   cute::print('\n');
      // }
    }
  }
};

}  // namespace kernel
}  // namespace inferx
