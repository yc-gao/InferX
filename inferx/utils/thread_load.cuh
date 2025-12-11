#pragma once

#include <cstdint>

#include "inferx/common/cuda.cuh"

namespace inferx {
namespace utils {

template <typename T>
INFERX_DEVICE auto ThreadLoad(T const* ptr, Int<1ul>) {
  return *ptr;
}

template <typename T>
INFERX_DEVICE auto ThreadLoad(T const* ptr, Int<2ul>) {
  auto tmp = *reinterpret_cast<std::int16_t const*>(ptr);
  return reinterpret_cast<T const&>(tmp);
}

template <typename T>
INFERX_DEVICE auto ThreadLoad(T const* ptr, Int<4ul>) {
  auto tmp = *reinterpret_cast<std::int32_t const*>(ptr);
  return reinterpret_cast<T const&>(tmp);
}

template <typename T>
INFERX_DEVICE auto ThreadLoad(T const* ptr, Int<8ul>) {
  auto tmp = *reinterpret_cast<std::int64_t const*>(ptr);
  return reinterpret_cast<T const&>(tmp);
}

template <typename T>
INFERX_DEVICE auto ThreadLoad(T const* ptr, Int<16ul>) {
  auto tmp = *reinterpret_cast<int4 const*>(ptr);
  return reinterpret_cast<T const&>(tmp);
}

template <typename T>
INFERX_DEVICE auto ThreadLoad(T const* ptr) {
  return ThreadLoad(ptr, Int<sizeof(T)>{});
}

}  // namespace utils
}  // namespace inferx
