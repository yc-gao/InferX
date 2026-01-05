#include <cstdint>

#include "inferx/common/Status.h"
#include "inferx/kernel/KernelOperation.h"
#include "inferx/kernel/KernelRegistry.h"
#include "inferx/kernel/WhereDispatcher.cuh"

namespace inferx {
namespace kernel {

class WhereKernel : public KernelOperation {
 public:
  static std::string GetType() { return "Where"; }

  using KernelOperation::KernelOperation;

  Status Execute(KernelExecContext &ctx) override {
    ir::BufferedTensorValue *y = GetOutput<ir::BufferedTensorValue>(0);
    ir::BufferedTensorValue *x0 = GetInput<ir::BufferedTensorValue>(0);
    ir::BufferedTensorValue *x1 = GetInput<ir::BufferedTensorValue>(1);
    ir::BufferedTensorValue *x2 = GetInput<ir::BufferedTensorValue>(2);

    if (GetByteSize(y->GetDtype()) == 4) {
      WhereDispatcher()(ctx.stream, x0->GetBuf<bool>(),
                        x1->GetBuf<std::int32_t>(), x2->GetBuf<std::int32_t>(),
                        y->GetBuf<std::int32_t>(), y->GetSize());
    } else if (GetByteSize(y->GetDtype()) == 2) {
      WhereDispatcher()(ctx.stream, x0->GetBuf<bool>(),
                        x1->GetBuf<std::int16_t>(), x2->GetBuf<std::int16_t>(),
                        y->GetBuf<std::int16_t>(), y->GetSize());
    } else if (GetByteSize(y->GetDtype()) == 1) {
      WhereDispatcher()(ctx.stream, x0->GetBuf<bool>(),
                        x1->GetBuf<std::int8_t>(), x2->GetBuf<std::int8_t>(),
                        y->GetBuf<std::int8_t>(), y->GetSize());
    } else {
      return MakeStatus(StatusCode::kUnimplemented,
                        "{} execute failed, unsupported dtype {}",
                        "WhereKernel", static_cast<int>(y->GetDtype()));
    }

    return MakeStatus();
  };
};
DECLARE_KERNEL(WhereKernel)

}  // namespace kernel
}  // namespace inferx
