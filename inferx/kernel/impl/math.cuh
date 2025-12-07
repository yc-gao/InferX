#pragma once

#include <cuda_fp16.h>

namespace inferx {
namespace kernel {

struct Identity {
  template <typename T>
  __forceinline__ __device__ T operator()(const T& val) {
    return val;
  }
};

struct Relu {
  __forceinline__ __device__ float operator()(const float& val) {
    return val > 0 ? val : 0;
  }
  __forceinline__ __device__ __half operator()(const __half& val) {
    return __hmax_nan(val, CUDART_ZERO_FP16);
  }
  __forceinline__ __device__ __half2 operator()(const __half2& val) {
    return __hmax2_nan(val, __half2(CUDART_ZERO_FP16, CUDART_ZERO_FP16));
  }
};

struct Abs {
  __forceinline__ __device__ float operator()(const float& val) {
    return val > 0 ? val : -val;
  }
  __forceinline__ __device__ __half operator()(const __half& val) {
    return __habs(val);
  }
  __forceinline__ __device__ __half2 operator()(const __half2& val) {
    return __habs2(val);
  }
};

template <typename...>
struct Seq;

template <>
struct Seq<> : public Identity {};

template <typename T, typename... Args>
struct Seq<T, Args...> {
  template <typename U>
  __forceinline__ __device__ U operator()(const U& val) {
    return T()(Seq<Args...>()(val));
  }
};

}  // namespace kernel
}  // namespace inferx
