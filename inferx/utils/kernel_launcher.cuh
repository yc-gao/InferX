#pragma once

#include "inferx/common/cuda.cuh"

namespace inferx {
namespace utils {

template <typename Op, typename... Args>
INFERX_GLOBAL void kernel_launcher(Op op, Args... args) {
  extern __shared__ char smem[];
  op.Execute(smem, args...);
}

}  // namespace utils
}  // namespace inferx
