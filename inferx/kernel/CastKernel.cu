#include <cuda_fp16.h>

#include "inferx/common/Status.h"
#include "inferx/common/datatype.h"
#include "inferx/common/math.cuh"
#include "inferx/kernel/KernelExecContext.h"
#include "inferx/kernel/KernelOperation.h"
#include "inferx/kernel/KernelRegistry.h"
#include "inferx/kernel/UnaryDispatcher.cuh"

namespace inferx {
namespace kernel {

class CastKernel : public KernelOperation {
 public:
  static std::string GetType() { return "Cast"; }

  using KernelOperation::KernelOperation;

  Status Execute(KernelExecContext &ctx) override {
    ir::BufferedTensorValue *y = GetOutput<ir::BufferedTensorValue>(0);
    ir::BufferedTensorValue *x = GetInput<ir::BufferedTensorValue>(0);

    if (x->GetDtype() == DataType::FLOAT16 &&
        y->GetDtype() == DataType::FLOAT32) {
      UnaryDispatcher()(ctx.stream, Cast<__half, float>(), x->GetBuf<__half>(),
                        y->GetBuf<float>(), y->GetSize());
    } else if (x->GetDtype() == DataType::FLOAT32 &&
               y->GetDtype() == DataType::FLOAT16) {
      UnaryDispatcher()(ctx.stream, Cast<float, __half>(), x->GetBuf<float>(),
                        y->GetBuf<__half>(), y->GetSize());
    } else if (x->GetDtype() == DataType::INT32 &&
               y->GetDtype() == DataType::FLOAT32) {
      UnaryDispatcher()(ctx.stream, Cast<int, float>(), x->GetBuf<int>(),
                        y->GetBuf<float>(), y->GetSize());
    } else if (x->GetDtype() == DataType::FLOAT32 &&
               y->GetDtype() == DataType::INT32) {
      UnaryDispatcher()(ctx.stream, Cast<float, int>(), x->GetBuf<float>(),
                        y->GetBuf<int>(), y->GetSize());
    } else {
      return MakeStatus(StatusCode::kUnimplemented,
                        "{} execute failed, unsupported cast from {} to {}",
                        "CastKernel", static_cast<int>(x->GetDtype()),
                        static_cast<int>(y->GetDtype()));
    }

    return MakeStatus();
  }
};
DECLARE_KERNEL(CastKernel)

}  // namespace kernel
}  // namespace inferx
