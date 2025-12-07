#pragma once

#include <cstddef>
#include <new>

#include <cuda_runtime.h>

namespace inferx {
namespace utils {

template <typename T = char>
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
  void copy_from_cpu(void *dst, void const *src, std::size_t byte_size) const {
    if (auto code = cudaMemcpy(dst, src, byte_size, cudaMemcpyHostToDevice);
        code != cudaSuccess) {
      throw std::bad_alloc();
    }
  }
  void copy_from_cpu(T *dst, T const *src, std::size_t n) const {
    copy_from_cpu(static_cast<void *>(dst), static_cast<void *>(src),
                  n * sizeof(T));
  }
  void copy_to_cpu(void *dst, void const *src, std::size_t byte_size) const {
    if (auto code = cudaMemcpy(dst, src, byte_size, cudaMemcpyDeviceToHost);
        code != cudaSuccess) {
      throw std::bad_alloc();
    }
  }
  void copy_to_cpu(T *dst, T const *src, std::size_t n) const {
    copy_to_cpu(static_cast<void *>(dst), static_cast<void *>(src),
                n * sizeof(T));
  }
};

}  // namespace utils
}  // namespace inferx
