#pragma once

#include <array>

#include <cuda_runtime.h>

#define INFERX_DEVICE __forceinline__ __device__
#define INFERX_HOST_DEVICE __forceinline__ __host__ __device__
#define INFERX_GLOBAL __global__

namespace inferx {

template <typename T, int N>
struct packed_type {
  using type = std::array<T, N>;
};

template <>
struct packed_type<float, 2> {
  using type = float2;
};
template <>
struct packed_type<float, 4> {
  using type = float4;
};

template <>
struct packed_type<int, 2> {
  using type = int2;
};

template <>
struct packed_type<int, 4> {
  using type = int4;
};

INFERX_DEVICE auto LaneId() {
  unsigned ret;
  asm("mov.u32 %0, %%laneid;" : "=r"(ret) :);
  return ret;
}
INFERX_DEVICE auto WarpId() {
  unsigned ret;
  asm("mov.u32 %0, %%warpid;" : "=r"(ret) :);
  return ret;
}
INFERX_DEVICE auto WarpDim() {
  unsigned ret;
  asm("mov.u32 %0, %%nwarpid;" : "=r"(ret) :);
  return ret;
}

}  // namespace inferx
