#pragma once

namespace inferx {
namespace utils {

template <typename T> class to_container {
public:
  template <typename SinglePassRange> T operator()(SinglePassRange &&r) const {
    return T(r.begin(), r.end());
  }
};

template <typename SinglePassRange, typename T>
T operator|(SinglePassRange &&r, const to_container<T> &f) {
  return f(std::forward<SinglePassRange>(r));
}

} // namespace utils
} // namespace inferx
