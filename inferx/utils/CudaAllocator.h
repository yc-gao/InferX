#pragma once

#include <cstddef>
#include <new>

#include <cuda_runtime.h>

namespace inferx {
namespace utils {

template <typename T>
class CudaAllocator {
 public:
  using value_type = T;
  using pointer_type = value_type *;

  T *allocate(std::size_t n) const {
    T *ptr = nullptr;
    if (cudaSuccess != cudaMalloc(&ptr, n * sizeof(T))) {
      throw std::bad_alloc();
    }
    return ptr;
  }
  void deallocate(T *p, std::size_t = 0) const {
    if (cudaSuccess != cudaFree(p)) {
      throw std::bad_alloc();
    }
  }
};

}  // namespace utils
}  // namespace inferx
