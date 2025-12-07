#pragma once

namespace inferx {
namespace utils {

template <typename Op, typename... Args>
__global__ void kernel_launcher(Op op, Args... args) {
  op.Execute(args...);
}

}  // namespace utils
}  // namespace inferx
