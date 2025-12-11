#pragma once

namespace inferx {
namespace utils {

template <auto N>
struct Int {
  static const auto value = N;
};

}  // namespace utils
}  // namespace inferx
