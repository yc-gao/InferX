#pragma once

#include <utility>

namespace inferx {
namespace utils {

template <typename Op, typename... Args>
__global__ void kernel_launcher(Op&& op, Args&&... args) {
  op.Execute(std::forward<Args>(args)...);
}

}  // namespace utils
}  // namespace inferx
