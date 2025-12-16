#pragma once

#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cute/algorithm/tensor_reduce.hpp>
#include <cute/tensor.hpp>

#include "inferx/common/cuda.cuh"
#include "inferx/common/math.cuh"
#include "inferx/utils/Int.h"
#include "inferx/utils/kernel_launcher.cuh"

namespace inferx {
namespace kernel {

struct OneThreadMultiLineReducer {
  template <typename T, typename F1, typename F2>
  bool operator()(cudaStream_t stream, T const* x, T* y, std::int64_t m,
                  std::int64_t n, bool keepdims, F1 f1, F2 f2) {
    constexpr auto max_supported_n = 128 / 8 / sizeof(T);
    return (*this)(stream, x, y, m, n, keepdims, f1, f2,
                   utils::Int<max_supported_n>{});
  }

  template <typename T, typename F1, typename F2, auto max_supported_n>
  bool operator()(cudaStream_t stream, T const* x, T* y, std::int64_t m,
                  std::int64_t n, bool keepdims, F1 f1, F2 f2,
                  utils::Int<max_supported_n>) {
    if constexpr (max_supported_n == 0) {
      return false;
    } else {
      if (n == max_supported_n) {
        (*this)(stream, x, y, m, utils::Int<max_supported_n>{}, keepdims, f1,
                f2);
        return true;
      } else {
        return (*this)(stream, x, y, m, n, keepdims, f1, f2,
                       utils::Int<max_supported_n - 1>{});
      }
    }
  }

  template <typename T, auto n, typename F1, typename F2>
  void operator()(cudaStream_t stream, T const* x, T* y, std::int64_t m,
                  utils::Int<n>, bool keepdims, F1 f1, F2 f2) {
    static_assert(sizeof(T) * n * 8 <= 128,
                  "unsupport line greater than 128bit");

    constexpr auto line_per_thread = 128 / 8 / sizeof(T) / n;
    const auto block_size = 128;
    const auto line_per_block = line_per_thread * block_size;
    const auto grid_size = (m + line_per_block - 1) / line_per_block;

    utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(
        *this, x, y, m, utils::Int<n>{}, keepdims,
        utils::Int<line_per_thread>{}, f1, f2);
  }

  template <typename T, auto n, auto line_per_thread, typename F1, typename F2>
  INFERX_DEVICE void Execute(void*, T const* x, T* y, std::int64_t m,
                             utils::Int<n>, bool keepdims,
                             utils::Int<line_per_thread>, F1 f1, F2 f2) {
    auto idx = threadIdx.x + blockIdx.x * blockDim.x;

    auto tensor_x = cute::make_tensor(cute::make_gmem_ptr(x),
                                      cute::make_shape(cute::Int<n>{}, m));
    auto thread_tensor_x = cute::local_tile(
        tensor_x, cute::make_tile(cute::Int<n>{}, cute::Int<line_per_thread>{}),
        idx);

    auto tensor_mask = cute::lazy::transform(
        cute::make_identity_tensor(cute::make_shape(m)),
        [&](const auto& c) { return cute::elem_less(c, cute::make_shape(m)); });
    auto thread_tensor_mask = cute::local_tile(
        tensor_mask, cute::make_tile(cute::Int<line_per_thread>{}), idx);

    auto frag = cute::make_tensor_like(thread_tensor_x);  // n, line_per_thread
    cute::clear(frag);
    auto frag_reduced = cute::make_tensor<T>(
        cute::make_shape(cute::Int<line_per_thread>{}));  // line_per_thread
    if (cute::reduce(thread_tensor_mask, true,
                     [](bool a, auto b) { return a && b; })) {
      cute::copy(thread_tensor_x, frag);
    } else {
      cute::copy_if(thread_tensor_mask, thread_tensor_x, frag);
    }
    cute::transform(frag, frag, f1);
    cute::batch_reduce(frag, frag_reduced);
    cute::transform(frag_reduced, frag_reduced, f2);
    if (keepdims) {
#pragma unroll
      for (auto i = 0; i < cute::size<1>(frag); i++) {
        cute::copy(frag_reduced, frag(cute::make_coord(i, cute::_)));
      }

      auto tensor_y = cute::make_tensor(cute::make_gmem_ptr(y),
                                        cute::make_shape(cute::Int<n>{}, m));
      auto thread_tensor_y = cute::local_tile(
          tensor_y,
          cute::make_tile(cute::Int<n>{}, cute::Int<line_per_thread>{}), idx);

      if (cute::reduce(thread_tensor_mask, true,
                       [](bool a, auto b) { return a && b; })) {
        cute::copy(frag, thread_tensor_y);
      } else {
        cute::copy_if(thread_tensor_mask, frag, thread_tensor_y);
      }
    } else {
      auto tensor_y =
          cute::make_tensor(cute::make_gmem_ptr(y), cute::make_shape(m));
      auto thread_tensor_y = cute::local_tile(
          tensor_y, cute::make_tile(cute::Int<line_per_thread>{}), idx);

      if (cute::reduce(thread_tensor_mask, true,
                       [](bool a, auto b) { return a && b; })) {
        cute::copy(frag_reduced, thread_tensor_y);
      } else {
        cute::copy_if(thread_tensor_mask, frag_reduced, thread_tensor_y);
      }
    }
  }
};

struct OneThreadOneLineReducer {
  template <typename T, typename F1, typename F2>
  bool operator()(cudaStream_t stream, T const* x, T* y, std::int64_t m,
                  std::int64_t n, bool keepdims, F1 f1, F2 f2) {
    constexpr auto max_supported_n = 64 / sizeof(T);
    return (*this)(stream, x, y, m, n, keepdims, f1, f2,
                   utils::Int<max_supported_n>{});
  }
  template <typename T, typename F1, typename F2, auto max_supported_n>
  bool operator()(cudaStream_t stream, T const* x, T* y, std::int64_t m,
                  std::int64_t n, bool keepdims, F1 f1, F2 f2,
                  utils::Int<max_supported_n>) {
    if constexpr (max_supported_n == 0) {
      return false;
    } else {
      if (n == max_supported_n) {
        (*this)(stream, x, y, m, utils::Int<max_supported_n>{}, keepdims, f1,
                f2);
        return true;
      } else {
        return (*this)(stream, x, y, m, n, keepdims, f1, f2,
                       utils::Int<max_supported_n - 1>{});
      }
    }
  }
  template <typename T, auto n, typename F1, typename F2>
  void operator()(cudaStream_t stream, T const* x, T* y, std::int64_t m,
                  utils::Int<n>, bool keepdims, F1 f1, F2 f2) {
    static_assert(sizeof(T) * n <= 64, "unsupport line greater than 128byte");

    const auto block_size = 128;
    const auto grid_size = (m + block_size - 1) / block_size;

    utils::kernel_launcher<<<grid_size, block_size, 0, stream>>>(
        *this, x, y, m, utils::Int<n>{}, keepdims, f1, f2);
  }
  template <typename T, auto n, typename F1, typename F2>
  INFERX_DEVICE void Execute(void*, T const* x, T* y, std::int64_t m,
                             utils::Int<n>, bool keepdims, F1 f1, F2 f2) {
    auto idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= m) {
      return;
    }

    auto tensor_x = cute::make_tensor(cute::make_gmem_ptr(x),
                                      cute::make_shape(cute::Int<n>{}, m));
    auto thread_tensor_x = tensor_x(cute::_, idx);

    auto frag = cute::make_tensor_like(thread_tensor_x);  // n, line_per_thread
    cute::clear(frag);
    cute::copy(thread_tensor_x, frag);
    cute::transform(frag, frag, f1);

    auto val = cute::reduce(frag, T{});
    val = f2(val);

    if (keepdims) {
      auto tensor_y = cute::make_tensor(cute::make_gmem_ptr(y),
                                        cute::make_shape(cute::Int<n>{}, m));
      auto thread_tensor_y = tensor_y(cute::_, idx);
      cute::fill(thread_tensor_y, val);
    } else {
      auto tensor_y =
          cute::make_tensor(cute::make_gmem_ptr(y), cute::make_shape(m));
      tensor_y(idx) = val;
    }
  }
};

struct LastDimReducer {
  template <typename T, typename F1, typename F2>
  void operator()(cudaStream_t stream, T const* x, T* y, std::int64_t m,
                  std::int64_t n, bool keepdims, F1 f1, F2 f2) {
    if (OneThreadMultiLineReducer()(stream, x, y, m, n, keepdims, f1, f2)) {
      return;
    }
    if (OneThreadOneLineReducer()(stream, x, y, m, n, keepdims, f1, f2)) {
      return;
    }
    throw std::runtime_error("unsupported last dim reducer");
  }
};

struct ReduceDispatcher {
  template <typename T, typename F1 = inferx::Identity,
            typename F2 = inferx::Identity>
  void operator()(cudaStream_t stream, T const* x, T* y,
                  const std::vector<std::int64_t>& shape, std::int64_t axes,
                  bool keepdims, F1 f1 = {}, F2 f2 = {}) {
    if (axes < 0) {
      axes = shape.size() + axes;
    }
    auto dim0 = std::reduce(shape.begin(), shape.begin() + axes, 1,
                            std::multiplies<>());
    auto dim1 = shape[axes];
    auto dim2 = std::reduce(shape.begin() + axes + 1, shape.end(), 1,
                            std::multiplies<>());

    if (dim2 == 1) {
      LastDimReducer()(stream, x, y, dim0, dim1, keepdims, f1, f2);
    } else if (axes == 2) {
      LastDimReducer()(stream, x, y, dim0, dim1, keepdims, f1, f2);
    } else if (axes == 1) {
      throw std::runtime_error("unsupported mid dim reduce");
    } else {
      throw std::runtime_error("unsupported first dim reduce");
    }
  }
};

}  // namespace kernel
}  // namespace inferx
