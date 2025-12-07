#include <cuda_fp16.h>

#include "inferx/common/Status.h"
#include "inferx/common/datatype.h"
#include "inferx/kernel/KernelExecContext.h"
#include "inferx/kernel/KernelOperation.h"
#include "inferx/kernel/KernelRegistry.h"
#include "inferx/kernel/impl/UnaryDispatcher.cuh"
#include "inferx/kernel/impl/math.cuh"

namespace inferx {
namespace kernel {

class ReluKernel : public KernelOperation {
 public:
  static std::string GetType() { return "Relu"; }

  using KernelOperation::KernelOperation;

  Status Execute(KernelExecContext &ctx) override {
    ir::BufferedTensorValue *y = GetOutput<ir::BufferedTensorValue>(0);
    ir::BufferedTensorValue *x = GetInput<ir::BufferedTensorValue>(0);

    if (y->GetDtype() == DataType::FLOAT32) {
      UnaryDispatcher<float, Relu>()(x->GetBuf<float>(), y->GetBuf<float>(),
                                     y->GetSize(), ctx.stream);
    } else if (y->GetDtype() == DataType::FLOAT16) {
      UnaryDispatcher<__half, Relu>()(x->GetBuf<__half>(), y->GetBuf<__half>(),
                                      y->GetSize(), ctx.stream);
    } else {
      return MakeStatus(StatusCode::kUnimplemented,
                        "ReluKernel execute failed, unsupported dtype %d",
                        static_cast<int>(y->GetDtype()));
    }
    return MakeStatus();
  }
};
DECLARE_KERNEL(ReluKernel)

}  // namespace kernel
}  // namespace inferx
