#pragma once

#include <cuda_fp16.h>

namespace inferx {
namespace kernel {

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

}  // namespace kernel
}  // namespace inferx
