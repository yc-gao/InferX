#pragma once

#include <algorithm>
#include <array>
namespace inferx {
namespace utils {

template <typename T>
class to_container {
 public:
  template <typename SinglePassRange>
  decltype(auto) operator()(SinglePassRange &&r) const {
    return T(r.begin(), r.end());
  }
};

template <typename T, auto N>
class to_container<std::array<T, N>> {
 public:
  template <typename SinglePassRange>
  decltype(auto) operator()(const SinglePassRange &r) const {
    std::array<T, N> tmp;
    std::copy(r.begin(), r.end(), tmp.begin());
    return tmp;
  }

  template <typename SinglePassRange>
  decltype(auto) operator()(SinglePassRange &&r) const {
    std::array<T, N> tmp;
    std::move(r.begin(), r.end(), tmp.begin());
    return tmp;
  }
};

template <typename SinglePassRange, typename T>
T operator|(SinglePassRange &&r, const to_container<T> &f) {
  return f(std::forward<SinglePassRange>(r));
}

}  // namespace utils
}  // namespace inferx
