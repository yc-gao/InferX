#pragma once

#include <cuda_runtime.h>

namespace inferx {
namespace kernel {

struct KernelExecContext {
  cudaStream_t stream;
};

}  // namespace kernel
}  // namespace inferx
