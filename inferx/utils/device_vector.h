#pragma once

#include <cstddef>
#include <memory>
#include <new>

#include <cuda_runtime.h>

namespace inferx {
namespace utils {

template <typename T>
class device_vector {
  struct cuda_deleter {
    void operator()(T* ptr) { cudaFree(ptr); }
  };

 public:
  using size_type = std::size_t;
  using value_type = T;
  using pointer_type = T*;

  device_vector() = default;
  device_vector(size_type len) : len_(len) {
    pointer_type ptr{};
    if (cudaSuccess != cudaMalloc(&ptr, sizeof(T) * len_)) {
      throw std::bad_alloc();
    }
    ptr_.reset(ptr);
  }

  size_type size() const { return len_; }
  pointer_type data() { return ptr_.get(); }

 private:
  size_type len_;
  std::unique_ptr<T[], cuda_deleter> ptr_;
};

}  // namespace utils
}  // namespace inferx
