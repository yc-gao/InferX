#pragma once

#include <cstddef>
#include <iterator>

#include "inferx/common/cuda.cuh"
#include "inferx/utils/Int.h"
#include "inferx/utils/thread_store.cuh"

namespace inferx {
namespace utils {

template <typename Iter>
INFERX_DEVICE void ThreadFillN(
    Iter beg, std::size_t n,
    typename std::iterator_traits<Iter>::value_type& val) {
  for (auto i = 0ul; i < n; i++) {
    beg[i] = val;
  }
}

INFERX_DEVICE void ThreadFillN(__half* beg, std::size_t n, const __half& val) {
  if (n > 4) {
    using vec_type = packed_type<__half, 4>::type;
    vec_type tmp;
    tmp.fill(val);
    for (auto i = 0ul; i < n / 4; i++) {
      ThreadStore(reinterpret_cast<vec_type*>(beg) + i, tmp);
    }
    beg += n & 0xfffffffffffffff0;
    n = n & 0xf;
  }
  if (n > 2) {
    using vec_type = packed_type<__half, 2>::type;
    vec_type tmp;
    tmp.fill(val);
    for (auto i = 0ul; i < n / 2; i++) {
      ThreadStore(reinterpret_cast<vec_type*>(beg) + i, tmp);
    }
    beg += n & 0xfffffffffffffffc;
    n = n & 0x3;
  }
  for (auto i = 0ul; i < n; i++) {
    beg[i] = val;
  }
}

template <typename Iter, auto N>
INFERX_DEVICE void ThreadFillN(
    Iter beg, Int<N>, typename std::iterator_traits<Iter>::value_type& val) {
#pragma unroll
  for (auto i = 0ul; i < N; i++) {
    beg[i] = val;
  }
}

}  // namespace utils
}  // namespace inferx
