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

class CastKernel : public KernelOperation {
 public:
  static std::string GetType() { return "Cast"; }

  using KernelOperation::KernelOperation;

  Status Execute(KernelExecContext &ctx) override {
    ir::BufferedTensorValue *y = GetOutput<ir::BufferedTensorValue>(0);
    ir::BufferedTensorValue *x = GetInput<ir::BufferedTensorValue>(0);

    if (x->GetDtype() == DataType::FLOAT16 &&
        y->GetDtype() == DataType::FLOAT32) {
      UnaryDispatcher<Cast<__half, float>, __half, float>()(
          ctx.stream, x->GetBuf<__half>(), y->GetBuf<float>(), y->GetSize());
    } else if (x->GetDtype() == DataType::FLOAT32 &&
               y->GetDtype() == DataType::FLOAT16) {
      UnaryDispatcher<Cast<float, __half>, float, __half>()(
          ctx.stream, x->GetBuf<float>(), y->GetBuf<__half>(), y->GetSize());
    } else if (x->GetDtype() == DataType::INT32 &&
               y->GetDtype() == DataType::FLOAT16) {
      UnaryDispatcher<Cast<int, __half>, int, __half>()(
          ctx.stream, x->GetBuf<int>(), y->GetBuf<__half>(), y->GetSize());
    } else if (x->GetDtype() == DataType::FLOAT16 &&
               y->GetDtype() == DataType::INT32) {
      UnaryDispatcher<Cast<__half, int>, __half, int>()(
          ctx.stream, x->GetBuf<__half>(), y->GetBuf<int>(), y->GetSize());
    } else if (x->GetDtype() == DataType::INT32 &&
               y->GetDtype() == DataType::FLOAT32) {
      UnaryDispatcher<Cast<int, float>, int, float>()(
          ctx.stream, x->GetBuf<int>(), y->GetBuf<float>(), y->GetSize());
    } else if (x->GetDtype() == DataType::FLOAT32 &&
               y->GetDtype() == DataType::INT32) {
      UnaryDispatcher<Cast<float, int>, float, int>()(
          ctx.stream, x->GetBuf<float>(), y->GetBuf<int>(), y->GetSize());
    } else {
      return MakeStatus(StatusCode::kUnimplemented,
                        "%s execute failed, unsupported cast from %d to %d",
                        "CastKernel", static_cast<int>(x->GetDtype()),
                        static_cast<int>(y->GetDtype()));
    }

    return MakeStatus();
  }
};
DECLARE_KERNEL(CastKernel)

}  // namespace kernel
}  // namespace inferx
