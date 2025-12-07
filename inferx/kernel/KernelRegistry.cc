#include "inferx/kernel/KernelRegistry.h"

namespace inferx {
namespace kernel {

KernelRegistry &KernelRegistry::Instance() {
  static KernelRegistry registry;
  return registry;
}

}  // namespace kernel
}  // namespace inferx
