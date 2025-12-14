#pragma once

#include <cuda_runtime.h>
#include <cute/algorithm/tensor_reduce.hpp>
#include <cute/tensor.hpp>

#include "inferx/common/cuda.cuh"
#include "inferx/utils/Int.h"
#include "inferx/utils/kernel_launcher.cuh"

namespace inferx {
namespace kernel {

struct UnaryDispatcher {
  template <typename Op, typename In, typename Out>
  void operator()(cudaStream_t stream, Op op, In const* x, Out* y,
                  std::size_t n) {
    const auto elem_per_thread = 128 / 8 / std::min(sizeof(In), sizeof(Out));
    const auto block_size = 128;
    const auto elem_per_block = elem_per_thread * block_size;
    const auto grid_size = (n + elem_per_block - 1) / elem_per_block;

    auto tensor_x = cute::make_tensor(cute::make_gmem_ptr(x),
                                      cute::make_layout(cute::make_shape(n)));
    auto tensor_y = cute::make_tensor(cute::make_gmem_ptr(y),
                                      cute::make_layout(cute::make_shape(n)));

    utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(
        *this, op, tensor_x, tensor_y, n, utils::Int<elem_per_thread>{});
  }
  template <typename Op, typename T1, typename T2, auto elem_per_thread>
  INFERX_DEVICE void Execute(void*, Op op, const T1& tensor_x, T2& tensor_y,
                             std::size_t n, utils::Int<elem_per_thread>) {
    auto gidx = blockIdx.x * blockDim.x + threadIdx.x;

    auto thread_tensor_x = cute::local_tile(
        tensor_x, cute::make_tile(cute::Int<elem_per_thread>{}), gidx);
    auto thread_tensor_y = cute::local_tile(
        tensor_y, cute::make_tile(cute::Int<elem_per_thread>{}), gidx);

    auto tensor_mask = cute::lazy::transform(
        cute::make_identity_tensor(cute::make_shape(n)),
        [&](const auto& c) { return cute::elem_less(c, cute::make_shape(n)); });
    auto thread_tensor_mask = cute::local_tile(
        tensor_mask, cute::make_tile(cute::Int<elem_per_thread>{}), gidx);

    auto frag_x = cute::make_tensor_like(thread_tensor_x);
    auto frag_y = cute::make_tensor_like(thread_tensor_y);
    if (cute::reduce(thread_tensor_mask, true,
                     [](bool a, auto b) { return a && b; })) {
      cute::copy(thread_tensor_x, frag_x);
      cute::transform(frag_x, frag_y, op);
      cute::copy(frag_y, thread_tensor_y);
    } else {
      cute::copy_if(thread_tensor_mask, thread_tensor_x, frag_x);
      cute::transform(frag_x, frag_y, op);
      cute::copy_if(thread_tensor_mask, frag_y, thread_tensor_y);
    }
  }
};

}  // namespace kernel
}  // namespace inferx
