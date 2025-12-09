#pragma once

#include "inferx/common/cuda.h"

namespace inferx {
namespace utils {

template <typename Op, typename... Args>
INFERX_GLOBAL void kernel_launcher(Op op, Args... args) {
  op.Execute(args...);
}

}  // namespace utils
}  // namespace inferx
