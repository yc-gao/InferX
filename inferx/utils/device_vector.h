#pragma once

#include <cstddef>
#include <memory>
#include <new>
#include <vector>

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
  using const_pointer_type = T const*;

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
  auto begin() { return data(); }
  auto end() { return data() + size(); }

  const_pointer_type data() const { return ptr_.get(); }
  auto begin() const { return data(); }
  auto end() const { return data() + size(); }

 private:
  size_type len_;
  std::unique_ptr<T[], cuda_deleter> ptr_;
};

template <typename T>
device_vector<T>& operator=(device_vector<T>& a, const std::vector<T>& b) {
  if (cudaSuccess != cudaMemcpy(a.data(), b.data(), a.size() * sizeof(T),
                                cudaMemcpyHostToDevice)) {
    throw std::runtime_error();
  }
  return a;
}

template <typename T>
std::vector<T>& operator=(std::vector<T>& a, const device_vector<T>& b) {
  if (cudaSuccess != cudaMemcpy(a.data(), b.data(), a.size() * sizeof(T),
                                cudaMemcpyDeviceToHost)) {
    throw std::runtime_error();
  }
  return a;
}

}  // namespace utils
}  // namespace inferx
