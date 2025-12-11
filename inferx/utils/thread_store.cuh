#pragma once

#include <cstdint>

#include "inferx/common/cuda.cuh"

namespace inferx {
namespace utils {

template <typename T>
INFERX_DEVICE void ThreadStore(T* ptr, T const& val, Int<1ul>) {
  *ptr = val;
}

template <typename T>
INFERX_DEVICE void ThreadStore(T* ptr, T const& val, Int<2ul>) {
  auto tmp = reinterpret_cast<const std::int16_t&>(val);
  *reinterpret_cast<std::int16_t*>(ptr) = tmp;
}

template <typename T>
INFERX_DEVICE void ThreadStore(T* ptr, T const& val, Int<4ul>) {
  auto tmp = reinterpret_cast<const int1&>(val);
  *reinterpret_cast<int1*>(ptr) = tmp;
}

template <typename T>
INFERX_DEVICE auto ThreadStore(T* ptr, T const& val, Int<8ul>) {
  auto tmp = reinterpret_cast<const int2&>(val);
  *reinterpret_cast<int2*>(ptr) = tmp;
}

template <typename T>
INFERX_DEVICE auto ThreadStore(T* ptr, T const& val, Int<16ul>) {
  auto tmp = reinterpret_cast<const int4&>(val);
  *reinterpret_cast<int4*>(ptr) = tmp;
}

template <typename T>
INFERX_DEVICE auto ThreadStore(T* ptr, const T& val) {
  return ThreadStore(ptr, val, Int<sizeof(T)>{});
}

}  // namespace utils
}  // namespace inferx
