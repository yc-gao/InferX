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
_DECLARE_KERNEL(NopKernel, "Reshape")
_DECLARE_KERNEL(NopKernel, "Flatten")
_DECLARE_KERNEL(NopKernel, "Squeeze")
_DECLARE_KERNEL(NopKernel, "Unsqueeze")

// TODO: impl
_DECLARE_KERNEL(NopKernel, "And")
_DECLARE_KERNEL(NopKernel, "Atan")
_DECLARE_KERNEL(NopKernel, "Concat")
_DECLARE_KERNEL(NopKernel, "Div")
_DECLARE_KERNEL(NopKernel, "Equal")
_DECLARE_KERNEL(NopKernel, "Gather")
_DECLARE_KERNEL(NopKernel, "Less")
_DECLARE_KERNEL(NopKernel, "Mul")
_DECLARE_KERNEL(NopKernel, "Pow")
_DECLARE_KERNEL(NopKernel, "ReduceL2")
_DECLARE_KERNEL(NopKernel, "ReduceSum")
_DECLARE_KERNEL(NopKernel, "Sign")
_DECLARE_KERNEL(NopKernel, "Slice")
_DECLARE_KERNEL(NopKernel, "Sub")
_DECLARE_KERNEL(NopKernel, "Where")

}  // namespace kernel
}  // namespace inferx
