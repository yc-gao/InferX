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
struct Neg {
  __forceinline__ __device__ float operator()(const float& val) { return -val; }
  __forceinline__ __device__ __half operator()(const __half& val) {
    return __hneg(val);
  }
  __forceinline__ __device__ __half2 operator()(const __half2& val) {
    return __hneg2(val);
  }
};
struct Sqrt {
  __forceinline__ __device__ float operator()(const float& val) {
    return sqrtf(val);
  }
  __forceinline__ __device__ __half operator()(const __half& val) {
    return hsqrt(val);
  }
  __forceinline__ __device__ __half2 operator()(const __half2& val) {
    return h2sqrt(val);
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

template <typename From, typename To>
struct Cast {
  __forceinline__ __device__ To operator()(const From& val) { return (To)val; }
};

template <>
struct Cast<__half, float> {
  __forceinline__ __device__ float operator()(const __half& val) {
    return (float)val;
  }
  __forceinline__ __device__ float2 operator()(const __half2& val) {
    return __half22float2(val);
  }
};

template <>
struct Cast<float, __half> {
  __forceinline__ __device__ __half operator()(const float& val) {
    return (__half)val;
  }
  __forceinline__ __device__ __half2 operator()(const float2& val) {
    return __float22half2_rn(val);
  }
};

template <>
struct Cast<int, __half> {
  __forceinline__ __device__ __half operator()(const int& val) {
    return (__half)val;
  }
  __forceinline__ __device__ __half2 operator()(const int2& val) {
    return __half2(val.x, val.y);
  }
};

template <>
struct Cast<__half, int> {
  __forceinline__ __device__ int operator()(const __half& val) {
    return (int)val;
  }
  __forceinline__ __device__ int2 operator()(const __half2& val) {
    return make_int2((int)val.x, (int)val.y);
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
