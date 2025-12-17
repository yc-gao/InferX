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
    if (m == 1 || n == 1) {
      UnaryDispatcher()(stream, Identity(), x, y, m * n);
    } else {
      auto block_tile = cute::make_shape(cute::Int<64>{}, cute::Int<64>{});

      auto tensor_x =
          cute::make_tensor(cute::make_gmem_ptr(x), cute::make_shape(n, m));
      auto tiled_tensor_x = cute::tiled_divide(tensor_x, block_tile);

      auto tensor_y =
          cute::make_tensor(cute::make_gmem_ptr(y), cute::make_shape(m, n));
      auto tiled_tensor_y =
          cute::tiled_divide(tensor_y, cute::reverse(block_tile));

      auto thread_layout =
          cute::make_layout(cute::make_shape(cute::Int<32>{}, cute::Int<4>{}));
      auto val_layout = cute::make_layout(cute::make_shape(
          cute::Int<std::max(1ul, 32 / 8 / sizeof(T))>{}, cute::Int<1>{}));

      auto tiled_copy = cute::make_tiled_copy(
          cute::Copy_Atom<cute::UniversalCopy<
                              cute::uint_byte_t<sizeof(T) * size(val_layout)>>,
                          T>{},
          thread_layout, val_layout);

      dim3 gridDim(cute::size<1>(tiled_tensor_x),
                   cute::size<2>(tiled_tensor_x));  // Grid shape corresponds to
                                                    // modes m' and n'
      dim3 blockDim(size(thread_layout));
      utils::kernel_launcher<<<gridDim, blockDim, sizeof(T) * size(block_tile),
                               stream>>>(*this, tiled_tensor_x, tiled_tensor_y,
                                         tiled_copy);
    }
  }

  template <typename TensorSrc, typename TensorDst, typename TiledCopy>
  INFERX_DEVICE void Execute(void* smem, TensorSrc const& tiled_tensor_x,
                             TensorDst& tiled_tensor_y, TiledCopy& tiled_copy) {
    auto thread_copy = tiled_copy.get_thread_slice(threadIdx.x);
    {
      auto block_tensor_x = tiled_tensor_x(cute::make_coord(cute::_, cute::_),
                                           blockIdx.x, blockIdx.y);
      auto thread_tensor_x = thread_copy.partition_S(block_tensor_x);

      auto tensor_smem = cute::make_tensor(
          reinterpret_cast<typename TensorSrc::value_type*>(smem),
          cute::make_layout(shape(block_tensor_x), cute::LayoutRight{}));
      auto thread_tensor_smem = thread_copy.partition_D(tensor_smem);

      cute::copy(thread_tensor_x, thread_tensor_smem);
    }
    __syncthreads();
    {
      auto block_tensor_y = tiled_tensor_y(cute::make_coord(cute::_, cute::_),
                                           blockIdx.y, blockIdx.x);
      auto thread_tensor_y = thread_copy.partition_S(block_tensor_y);

      auto tensor_smem = cute::make_tensor(
          reinterpret_cast<typename TensorSrc::value_type*>(smem),
          shape(block_tensor_y));
      auto thread_tensor_smem = thread_copy.partition_D(tensor_smem);

      cute::copy(tiled_copy, thread_tensor_smem, thread_tensor_y);
    }
  }
};

}  // namespace kernel
}  // namespace inferx
