#include "inferx/common/Status.h"
#include "inferx/kernel/KernelOperation.h"
#include "inferx/kernel/KernelRegistry.h"

namespace inferx {
namespace kernel {

class EmptyKernel : public KernelOperation {
 public:
  using KernelOperation::KernelOperation;

  Status Execute(KernelExecContext &) override { return MakeStatus(); };
};
_DECLARE_KERNEL(EmptyKernel, "Reshape")
_DECLARE_KERNEL(EmptyKernel, "Flatten")
_DECLARE_KERNEL(EmptyKernel, "Squeeze")
_DECLARE_KERNEL(EmptyKernel, "Unsqueeze")

}  // namespace kernel
}  // namespace inferx
