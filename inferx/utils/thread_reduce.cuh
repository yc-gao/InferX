#pragma once

#include <cstddef>
#include <iterator>

#include <cuda_fp16.h>

#include "inferx/common/cuda.cuh"
#include "inferx/common/math.cuh"
#include "inferx/utils/thread_load.cuh"

namespace inferx {
namespace utils {

template <typename Iter, typename BinaryOp, typename F = Identity>
INFERX_DEVICE auto ThreadReduceN(
    Iter beg, std::size_t n,
    typename std::iterator_traits<Iter>::value_type init, BinaryOp binary_op,
    F unary_op = F{}) {
  for (auto i = 0ul; i < n; i++) {
    init = binary_op(init, unary_op(beg[i]));
  }
  return init;
}

template <typename BinaryOp, typename F = Identity>
INFERX_DEVICE auto ThreadReduceN(__half const* beg, std::size_t n, __half init,
                                 BinaryOp binary_op, F unary_op = F{}) {
  if (n > 4) {
    using vec_type = packed_type<__half, 4>::type;
    for (auto i = 1ul; i < n / 4; i++) {
      auto tmp = ThreadLoad(reinterpret_cast<vec_type const*>(beg) + i);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        init = binary_op(init, unary_op(tmp[j]));
      }
    }
    beg += n & 0xfffffffffffffff0;
    n = n & 0xf;
  }
  if (n > 2) {
    using vec_type = packed_type<__half, 2>::type;
    for (auto i = 1ul; i < n / 2; i++) {
      auto tmp = ThreadLoad(reinterpret_cast<vec_type const*>(beg) + i);
#pragma unroll
      for (auto j = 0; j < 2; j++) {
        init = binary_op(init, unary_op(tmp[j]));
      }
    }
    beg += n & 0xfffffffffffffffc;
    n = n & 0x3;
  }
  for (auto i = 0ul; i < n; i++) {
    init = binary_op(init, unary_op(beg[i]));
  }
  return init;
}

template <typename Iter, auto N, typename BinaryOp, typename F = Identity>
INFERX_DEVICE auto ThreadReduceN(
    Iter beg, Int<N>, typename std::iterator_traits<Iter>::value_type init,
    BinaryOp binary_op, F unary_op = F{}) {
#pragma unroll
  for (auto i = 0ul; i < N; i++) {
    init = binary_op(init, unary_op(beg[i]));
  }
  return init;
}

}  // namespace utils
}  // namespace inferx
