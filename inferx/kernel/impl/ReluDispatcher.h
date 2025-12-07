#pragma once

#include <cstddef>

#include <cuda_runtime.h>

namespace inferx {
namespace kernel {

template <typename T>
class ReluDispatcher;

template <>
class ReluDispatcher<float> {
 public:
  void operator()(float* x, float* y, std::size_t n, cudaStream_t stream) {
    // TODO: impl
  }
};

}  // namespace kernel
}  // namespace inferx
