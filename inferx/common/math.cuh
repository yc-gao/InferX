#pragma once

#include <cuda_fp16.h>

#include "inferx/common/cuda.cuh"

namespace inferx {

struct Identity {
  template <typename T>
  INFERX_DEVICE T operator()(const T& val) {
    return val;
  }
};

template <typename...>
struct Seq;

template <>
struct Seq<> : public Identity {};

template <typename T, typename... Args>
struct Seq<T, Args...> {
  template <typename U>
  INFERX_DEVICE U operator()(const U& val) {
    return T()(Seq<Args...>()(val));
  }
};

struct Abs {
  INFERX_DEVICE float operator()(const float& val) {
    return val > 0 ? val : -val;
  }
  INFERX_DEVICE __half operator()(const __half& val) { return __habs(val); }
  INFERX_DEVICE __half2 operator()(const __half2& val) { return __habs2(val); }
};
struct Neg {
  INFERX_DEVICE float operator()(const float& val) { return -val; }
  INFERX_DEVICE __half operator()(const __half& val) { return __hneg(val); }
  INFERX_DEVICE __half2 operator()(const __half2& val) { return __hneg2(val); }
};

struct Sin {
  INFERX_DEVICE __half operator()(const __half& val) { return hsin(val); }
  INFERX_DEVICE __half2 operator()(const __half2& val) { return h2sin(val); }
};
struct Cos {
  INFERX_DEVICE __half operator()(const __half& val) { return hcos(val); }
  INFERX_DEVICE __half2 operator()(const __half2& val) { return h2cos(val); }
};
struct Atan {
  INFERX_DEVICE float operator()(const float& val) { return atanf(val); }
  INFERX_DEVICE __half operator()(const __half& val) { return atanf(val); }
  INFERX_DEVICE __half2 operator()(const __half2& val) {
    return __half2((*this)(val.x), (*this)(val.y));
  }
};

struct Pow {
  INFERX_HOST_DEVICE Pow(float exponent) : exponent(exponent) {}

  INFERX_DEVICE float operator()(const float& val) {
    return powf(val, exponent);
  }
  INFERX_DEVICE __half operator()(const __half& val) {
    return (*this)((float)val);
  }
  INFERX_DEVICE __half2 operator()(const __half2& val) {
    return __half2((*this)(val.x), (*this)(val.y));
  }

  float exponent;
};
struct Square {
  INFERX_DEVICE float operator()(const float& val) { return val * val; }
  INFERX_DEVICE __half operator()(const __half& val) { return val * val; }
  INFERX_DEVICE __half2 operator()(const __half2& val) { return val * val; }
};
struct Sqrt {
  INFERX_DEVICE float operator()(const float& val) { return sqrtf(val); }
  INFERX_DEVICE __half operator()(const __half& val) { return hsqrt(val); }
  INFERX_DEVICE __half2 operator()(const __half2& val) { return h2sqrt(val); }
};
struct Log {
  INFERX_DEVICE __half operator()(const __half& val) { return hlog(val); }
  INFERX_DEVICE __half2 operator()(const __half2& val) { return h2log(val); }
};
struct Log10 {
  INFERX_DEVICE __half operator()(const __half& val) { return hlog10(val); }
  INFERX_DEVICE __half2 operator()(const __half2& val) { return h2log10(val); }
};
struct Log2 {
  INFERX_DEVICE __half operator()(const __half& val) { return hlog2(val); }
  INFERX_DEVICE __half2 operator()(const __half2& val) { return h2log2(val); }
};

struct Ceil {
  INFERX_DEVICE __half operator()(const __half& val) { return hceil(val); }
  INFERX_DEVICE __half2 operator()(const __half2& val) { return h2ceil(val); }
};
struct Floor {
  INFERX_DEVICE __half operator()(const __half& val) { return hfloor(val); }
  INFERX_DEVICE __half2 operator()(const __half2& val) { return h2floor(val); }
};

struct Relu {
  INFERX_DEVICE float operator()(const float& val) { return val > 0 ? val : 0; }
  INFERX_DEVICE __half operator()(const __half& val) {
    return __hmax_nan(val, CUDART_ZERO_FP16);
  }
  INFERX_DEVICE __half2 operator()(const __half2& val) {
    return __hmax2_nan(val, __half2(CUDART_ZERO_FP16, CUDART_ZERO_FP16));
  }
};

template <typename From, typename To>
struct Cast {
  INFERX_DEVICE To operator()(const From& val) { return (To)val; }
};

template <>
struct Cast<__half, float> {
  INFERX_DEVICE float operator()(const __half& val) { return (float)val; }
  INFERX_DEVICE float2 operator()(const __half2& val) {
    return __half22float2(val);
  }
};

template <>
struct Cast<float, __half> {
  INFERX_DEVICE __half operator()(const float& val) { return (__half)val; }
  INFERX_DEVICE __half2 operator()(const float2& val) {
    return __float22half2_rn(val);
  }
};

template <>
struct Cast<int, __half> {
  INFERX_DEVICE __half operator()(const int& val) { return (__half)val; }
  INFERX_DEVICE __half2 operator()(const int2& val) {
    return __half2(val.x, val.y);
  }
};

template <>
struct Cast<__half, int> {
  INFERX_DEVICE int operator()(const __half& val) { return (int)val; }
  INFERX_DEVICE int2 operator()(const __half2& val) {
    return make_int2((int)val.x, (int)val.y);
  }
};

struct Sign {
  template <typename T>
  INFERX_DEVICE T operator()(const T& val) {
    return val > (T)0 ? 1 : -1;
  }
  INFERX_DEVICE __half2 operator()(const __half2& val) {
    return __half2((*this)(val.x), (*this)(val.y));
  }
};

struct Add {
  template <typename T>
  INFERX_DEVICE float operator()(const T& a, const T& b) {
    return a + b;
  }
  INFERX_DEVICE __half2 operator()(const __half2& a, const __half2& b) {
    return __hadd2(a, b);
  }
};
struct Sub {
  template <typename T>
  INFERX_DEVICE float operator()(const T& a, const T& b) {
    return a + b;
  }
  INFERX_DEVICE __half2 operator()(const __half2& a, const __half2& b) {
    return __hsub2(a, b);
  }
};
struct Mul {
  template <typename T>
  INFERX_DEVICE float operator()(const T& a, const T& b) {
    return a + b;
  }
  INFERX_DEVICE __half2 operator()(const __half2& a, const __half2& b) {
    return __hmul2(a, b);
  }
};
struct Div {
  template <typename T>
  INFERX_DEVICE float operator()(const T& a, const T& b) {
    return a + b;
  }
  INFERX_DEVICE __half2 operator()(const __half2& a, const __half2& b) {
    return __h2div(a, b);
  }
};

struct Equal {
  template <typename T>
  INFERX_DEVICE auto operator()(const T& a, const T& b) {
    return a == b;
  }
};
struct Less {
  template <typename T>
  INFERX_DEVICE auto operator()(const T& a, const T& b) {
    return a < b;
  }
};
struct Greater {
  template <typename T>
  INFERX_DEVICE auto operator()(const T& a, const T& b) {
    return a > b;
  }
};
struct And {
  template <typename T>
  INFERX_DEVICE auto operator()(const T& a, const T& b) {
    return a && b;
  }
};
struct Or {
  template <typename T>
  INFERX_DEVICE auto operator()(const T& a, const T& b) {
    return a || b;
  }
};

}  // namespace inferx
