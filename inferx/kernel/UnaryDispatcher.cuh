#pragma once

#include <cuda_runtime.h>
#include <cute/algorithm/tensor_reduce.hpp>
#include <cute/tensor.hpp>

#include "inferx/common/cuda.cuh"
#include "inferx/utils/kernel_launcher.cuh"

namespace inferx {
namespace kernel {

template <typename Op, typename In, typename Out>
struct UnaryDispatcher {
  static constexpr auto elem_per_thread =
      128 / 8 / std::min(sizeof(In), sizeof(Out));
  static constexpr auto block_size = 128;
  static constexpr auto elem_per_block = elem_per_thread * block_size;

  template <typename... Args>
  void operator()(cudaStream_t stream, In const* x, Out* y, std::size_t n,
                  Args&&... args) {
    const auto grid_size = (n + elem_per_block - 1) / elem_per_block;

    auto tensor_x = cute::make_tensor(cute::make_gmem_ptr(x),
                                      cute::make_layout(cute::make_shape(n)));
    auto tiled_tensor_x = cute::tiled_divide(
        tensor_x, cute::make_shape(cute::Int<elem_per_thread>{}));

    auto tensor_y = cute::make_tensor(cute::make_gmem_ptr(y),
                                      cute::make_layout(cute::make_shape(n)));
    auto tiled_tensor_y = cute::tiled_divide(
        tensor_y, cute::make_shape(cute::Int<elem_per_thread>{}));

    auto tensor_identity = cute::make_identity_tensor(cute::make_shape(n));
    auto tiled_tensor_identity = cute::tiled_divide(
        tensor_identity, cute::make_shape(cute::Int<elem_per_thread>{}));

    utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(
        *this, tiled_tensor_x, tiled_tensor_y, tiled_tensor_identity, n,
        args...);
  }
  template <typename... Args, typename T1, typename T2, typename T3>
  INFERX_DEVICE void Execute(void*, const T1& tiled_tensor_x,
                             T2& tiled_tensor_y,
                             const T3& tiled_tensor_identity, std::size_t n,
                             Args&&... args) {
    auto gidx = blockIdx.x * blockDim.x + threadIdx.x;

    auto thread_tensor_x = tiled_tensor_x(cute::_, gidx);
    auto thread_tensor_y = tiled_tensor_y(cute::_, gidx);

    auto thread_tensor_mask = cute::make_tensor<bool>(shape(thread_tensor_x));
    cute::transform(tiled_tensor_identity(cute::_, gidx), thread_tensor_mask,
                    [&](auto const& coord) {
                      return cute::elem_less(coord, cute::make_shape(n));
                    });

    auto frag_x = cute::make_tensor_like(thread_tensor_x);
    auto frag_y = cute::make_tensor_like(thread_tensor_y);
    if (cute::reduce(thread_tensor_mask, true,
                     [](bool a, auto b) { return a && b; })) {
      cute::copy(thread_tensor_x, frag_x);
      cute::transform(frag_x, frag_y, Op(args...));
      cute::copy(frag_y, thread_tensor_y);
    } else {
      cute::copy_if(thread_tensor_mask, thread_tensor_x, frag_x);
      cute::transform(frag_x, frag_y, Op(args...));
      cute::copy_if(thread_tensor_mask, frag_y, thread_tensor_y);
    }
  }
};

}  // namespace kernel
}  // namespace inferx
