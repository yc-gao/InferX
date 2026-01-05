#pragma once
#include <cstddef>

#include <cuda_runtime.h>
#include <cute/algorithm/tensor_reduce.hpp>
#include <cute/tensor.hpp>

#include "inferx/utils/Int.h"
#include "inferx/utils/kernel_launcher.cuh"

namespace inferx {
namespace kernel {

struct WhereDispatcher {
  template <typename T>
  void operator()(cudaStream_t stream, bool const* x0, T const* x1, T const* x2,
                  T* y, std::size_t n) {
    const auto elem_per_thread = 128 / 8 / sizeof(T);
    const auto block_size = 128;
    const auto elem_per_block = elem_per_thread * block_size;
    const auto grid_size = (n + elem_per_block - 1) / elem_per_block;

    auto tensor_x0 = cute::make_tensor(cute::make_gmem_ptr(x0),
                                       cute::make_layout(cute::make_shape(n)));
    auto tensor_x1 = cute::make_tensor(cute::make_gmem_ptr(x1),
                                       cute::make_layout(cute::make_shape(n)));
    auto tensor_x2 = cute::make_tensor(cute::make_gmem_ptr(x2),
                                       cute::make_layout(cute::make_shape(n)));
    auto tensor_y = cute::make_tensor(cute::make_gmem_ptr(y),
                                      cute::make_layout(cute::make_shape(n)));

    utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(
        *this, tensor_x0, tensor_x1, tensor_x2, tensor_y, n,
        utils::Int<elem_per_thread>{});
  }

  template <typename T0, typename T1, typename T2, typename T3,
            auto elem_per_thread>
  INFERX_DEVICE void Execute(void*, const T0& tensor_x0, const T1& tensor_x1,
                             const T2& tensor_x2, T3& tensor_y, std::size_t n,
                             utils::Int<elem_per_thread>) {
    auto gidx = blockIdx.x * blockDim.x + threadIdx.x;

    auto thread_tensor_y = cute::local_tile(
        tensor_y, cute::make_tile(cute::Int<elem_per_thread>{}), gidx);
    auto thread_tensor_x0 = cute::local_tile(
        tensor_x0, cute::make_tile(cute::Int<elem_per_thread>{}), gidx);
    auto thread_tensor_x1 = cute::local_tile(
        tensor_x1, cute::make_tile(cute::Int<elem_per_thread>{}), gidx);
    auto thread_tensor_x2 = cute::local_tile(
        tensor_x2, cute::make_tile(cute::Int<elem_per_thread>{}), gidx);

    auto tensor_mask = cute::lazy::transform(
        cute::make_identity_tensor(cute::make_shape(n)),
        [&](const auto& c) { return cute::elem_less(c, cute::make_shape(n)); });
    auto thread_tensor_mask = cute::local_tile(
        tensor_mask, cute::make_tile(cute::Int<elem_per_thread>{}), gidx);

    auto frag_x0 = cute::make_tensor_like(thread_tensor_x0);
    auto frag_x1 = cute::make_tensor_like(thread_tensor_x1);
    auto frag_x2 = cute::make_tensor_like(thread_tensor_x2);
    auto frag_y = cute::make_tensor_like(thread_tensor_y);

    if (cute::reduce(thread_tensor_mask, true,
                     [](bool a, auto b) { return a && b; })) {
      cute::copy(thread_tensor_x0, frag_x0);
      cute::copy(thread_tensor_x1, frag_x1);
      cute::copy(thread_tensor_x2, frag_x2);
#pragma unroll
      for (int i = 0; i < cute::size(frag_x0); ++i) {
        frag_y(i) = frag_x0(i) ? frag_x1(i) : frag_x2(i);
      }
      cute::copy(frag_y, thread_tensor_y);
    } else {
      cute::copy_if(thread_tensor_mask, thread_tensor_x0, frag_x0);
      cute::copy_if(thread_tensor_mask, thread_tensor_x1, frag_x1);
      cute::copy_if(thread_tensor_mask, thread_tensor_x2, frag_x2);
#pragma unroll
      for (int i = 0; i < cute::size(frag_x0); ++i) {
        frag_y(i) = frag_x0(i) ? frag_x1(i) : frag_x2(i);
      }
      cute::copy_if(thread_tensor_mask, frag_y, thread_tensor_y);
    }
  }
};

}  // namespace kernel
}  // namespace inferx
