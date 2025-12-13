#include "inferx/common/Status.h"
#include "inferx/kernel/KernelOperation.h"
#include "inferx/kernel/KernelRegistry.h"

namespace inferx {
namespace kernel {

class NopKernel : public KernelOperation {
 public:
  static std::string GetType() { return "Nop"; }

  using KernelOperation::KernelOperation;

  Status Execute(KernelExecContext &) override { return MakeStatus(); };
};
DECLARE_KERNEL(NopKernel)

// TODO: impl
_DECLARE_KERNEL(NopKernel, "Gather")
_DECLARE_KERNEL(NopKernel, "Concat")
_DECLARE_KERNEL(NopKernel, "Slice")
_DECLARE_KERNEL(NopKernel, "Where")

}  // namespace kernel
}  // namespace inferx
