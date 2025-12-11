#pragma once

#include <cstddef>

#include <cuda_fp16.h>

#include "inferx/common/cuda.cuh"

namespace inferx {
namespace utils {

template <typename Iter, typename BinaryOp>
INFERX_DEVICE auto WarpReduceN(
    Iter beg, std::size_t n,
    typename std::iterator_traits<Iter>::value_type init, BinaryOp binary_op) {
  for (auto i = LaneId(); i < n; i += warpSize) {
    init = binary_op(init, beg[i]);
  }
#pragma unroll
  for (int i = 16; i >= 1; i /= 2) {
    init = binary_op(init, __shfl_xor_sync(0xffffffff, init, i, warpSize));
  }
  return init;
}

template <typename BinaryOp>
INFERX_DEVICE auto WarpReduceN(__half const* beg, std::size_t n, __half init,
                               BinaryOp binary_op) {
  if (n > warpSize * 2) {
    __half2 val(init, init);
    for (auto i = LaneId(); i < n / 2; i += warpSize) {
      val = binary_op(val, reinterpret_cast<__half2 const*>(beg)[i]);
    }
    init = binary_op(binary_op(init, val.x), val.y);

    beg += n & 0xfffffffffffffffe;
    n = n & 0x1;
  }
  for (auto i = LaneId(); i < n; i += warpSize) {
    init = binary_op(init, beg[i]);
  }
#pragma unroll
  for (int i = 16; i >= 1; i /= 2) {
    init = binary_op(init, __shfl_xor_sync(0xffffffff, init, i, warpSize));
  }
  return init;
}

}  // namespace utils
}  // namespace inferx
