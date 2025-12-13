#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cute/algorithm/tensor_reduce.hpp>
#include <cute/tensor.hpp>

#include "inferx/common/cuda.cuh"
#include "inferx/utils/kernel_launcher.cuh"

namespace inferx {
namespace kernel {

struct BinaryDispatcher {
  template <typename Op, typename T0, typename T1, typename T2>
  void operator()(cudaStream_t stream, Op&& op, T0 const* a,
                  std::vector<std::int64_t> const& shape_a, T1 const* b,
                  std::vector<std::int64_t> const& shape_b, T2* c,
                  std::vector<std::int64_t> const& shape_c) {
    if (shape_a == shape_c && shape_b == shape_c) {
      auto size =
          std::reduce(shape_c.begin(), shape_c.end(), 1, std::multiplies<>());
      (*this)(stream, std::forward<Op>(op), a, b, c, size);
    } else {
      throw std::runtime_error("unsupport broadcasting binary operation");
    }
  }
  template <typename Op, typename T0, typename T1, typename T2>
  void operator()(cudaStream_t stream, Op&& op, T0 const* a, T1 const* b, T2* c,
                  std::size_t n) {
    const auto elem_per_thread =
        128 / 8 / std::min(sizeof(T0), std::min(sizeof(T1), sizeof(T2)));
    const auto block_size = 128;
    const auto elem_per_block = elem_per_thread * block_size;
    const auto grid_size = (n + elem_per_block - 1) / elem_per_block;

    auto tensor_identity = cute::make_identity_tensor(cute::make_shape(n));
    auto tiled_tensor_identity = cute::tiled_divide(
        tensor_identity, cute::make_shape(cute::Int<elem_per_thread>{}));

    auto tensor_a = cute::make_tensor(cute::make_gmem_ptr(a),
                                      cute::make_layout(cute::make_shape(n)));
    auto tiled_tensor_a = cute::tiled_divide(
        tensor_a, cute::make_shape(cute::Int<elem_per_thread>{}));

    auto tensor_b = cute::make_tensor(cute::make_gmem_ptr(b),
                                      cute::make_layout(cute::make_shape(n)));
    auto tiled_tensor_b = cute::tiled_divide(
        tensor_b, cute::make_shape(cute::Int<elem_per_thread>{}));

    auto tensor_c = cute::make_tensor(cute::make_gmem_ptr(c),
                                      cute::make_layout(cute::make_shape(n)));
    auto tiled_tensor_c = cute::tiled_divide(
        tensor_c, cute::make_shape(cute::Int<elem_per_thread>{}));

    utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(
        *this, op, tiled_tensor_a, tiled_tensor_b, tiled_tensor_c,
        tiled_tensor_identity, n);
  }

  template <typename Op, typename T1, typename T2, typename T3, typename T4>
  INFERX_DEVICE void Execute(void*, Op op, const T1& tiled_tensor_a,
                             const T2& tiled_tensor_b, T3& tiled_tensor_c,
                             const T4& tiled_tensor_identity, std::size_t n) {
    auto gidx = blockIdx.x * blockDim.x + threadIdx.x;

    auto thread_tensor_a = tiled_tensor_a(cute::_, gidx);
    auto thread_tensor_b = tiled_tensor_b(cute::_, gidx);
    auto thread_tensor_c = tiled_tensor_c(cute::_, gidx);

    auto thread_tensor_mask = cute::make_tensor<bool>(shape(thread_tensor_c));
    cute::transform(tiled_tensor_identity(cute::_, gidx), thread_tensor_mask,
                    [&](auto const& coord) {
                      return cute::elem_less(coord, cute::make_shape(n));
                    });

    auto frag_a = cute::make_tensor_like(thread_tensor_a);
    auto frag_b = cute::make_tensor_like(thread_tensor_b);
    auto frag_c = cute::make_tensor_like(thread_tensor_c);
    if (cute::reduce(thread_tensor_mask, true,
                     [](bool a, auto b) { return a && b; })) {
      cute::copy(thread_tensor_a, frag_a);
      cute::copy(thread_tensor_b, frag_b);
      cute::transform(frag_a, frag_b, frag_c, op);
      cute::copy(frag_c, thread_tensor_c);
    } else {
      cute::copy_if(thread_tensor_mask, thread_tensor_a, frag_a);
      cute::copy_if(thread_tensor_mask, thread_tensor_b, frag_b);
      cute::transform(frag_a, frag_b, frag_c, op);
      cute::copy_if(thread_tensor_mask, frag_c, thread_tensor_c);
    }
  }
};

}  // namespace kernel
}  // namespace inferx
