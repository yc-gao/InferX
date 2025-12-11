#pragma once

#include <cstddef>

#include <cuda_fp16.h>

#include "inferx/common/cuda.cuh"
#include "inferx/common/math.cuh"

namespace inferx {
namespace utils {

template <typename Iter, typename BinaryOp, typename F = Identity>
INFERX_DEVICE auto WarpReduceN(
    Iter beg, std::size_t n,
    typename std::iterator_traits<Iter>::value_type init, BinaryOp binary_op,
    F unary_op = F{}) {
  for (auto i = LaneId(); i < n; i += warpSize) {
    init = binary_op(init, unary_op(beg[i]));
  }
#pragma unroll
  for (int i = 16; i >= 1; i /= 2) {
    init = binary_op(init, __shfl_xor_sync(0xffffffff, init, i, warpSize));
  }
  return init;
}

template <typename BinaryOp, typename F = Identity>
INFERX_DEVICE auto WarpReduceN(__half const* beg, std::size_t n, __half init,
                               BinaryOp binary_op, F unary_op = F{}) {
  if (n > warpSize * 2) {
    __half2 val(init, init);
    for (auto i = LaneId(); i < n / 2; i += warpSize) {
      val = binary_op(val, unary_op(reinterpret_cast<__half2 const*>(beg)[i]));
    }
    init = binary_op(binary_op(init, val.x), val.y);

    beg += n & 0xfffffffffffffffe;
    n = n & 0x1;
  }
  for (auto i = LaneId(); i < n; i += warpSize) {
    init = binary_op(init, unary_op(beg[i]));
  }
#pragma unroll
  for (int i = 16; i >= 1; i /= 2) {
    init = binary_op(init, __shfl_xor_sync(0xffffffff, init, i, warpSize));
  }
  return init;
}

}  // namespace utils
}  // namespace inferx
