#include <cuda_fp16.h>

#include "inferx/common/Status.h"
#include "inferx/common/datatype.h"
#include "inferx/common/math.cuh"
#include "inferx/kernel/KernelExecContext.h"
#include "inferx/kernel/KernelOperation.h"
#include "inferx/kernel/KernelRegistry.h"
#include "inferx/kernel/UnaryDispatcher.cuh"

#define UNARY_KERNEL(cls, op_type)                                             \
  class cls : public KernelOperation {                                         \
   public:                                                                     \
    static std::string GetType() { return #op_type; }                          \
                                                                               \
    using KernelOperation::KernelOperation;                                    \
                                                                               \
    Status Execute(KernelExecContext &ctx) override {                          \
      ir::BufferedTensorValue *y = GetOutput<ir::BufferedTensorValue>(0);      \
      ir::BufferedTensorValue *x = GetInput<ir::BufferedTensorValue>(0);       \
                                                                               \
      if (y->GetDtype() == DataType::FLOAT32) {                                \
        UnaryDispatcher<op_type, float, float>()(                              \
            ctx.stream, x->GetBuf<float>(), y->GetBuf<float>(), y->GetSize()); \
      } else if (y->GetDtype() == DataType::FLOAT16) {                         \
        UnaryDispatcher<op_type, __half, __half>()(                            \
            ctx.stream, x->GetBuf<__half>(), y->GetBuf<__half>(),              \
            y->GetSize());                                                     \
      } else {                                                                 \
        return MakeStatus(StatusCode::kUnimplemented,                          \
                          "%s execute failed, unsupported dtype %d", #cls,     \
                          static_cast<int>(y->GetDtype()));                    \
      }                                                                        \
      return MakeStatus();                                                     \
    }                                                                          \
  };                                                                           \
  DECLARE_KERNEL(cls)

namespace inferx {
namespace kernel {

UNARY_KERNEL(AbsKernel, Abs)
UNARY_KERNEL(NegKernel, Neg)
UNARY_KERNEL(SignKernel, Sign)

UNARY_KERNEL(SinKernel, Sin)
UNARY_KERNEL(CosKernel, Cos)
UNARY_KERNEL(AtanKernel, Atan)
UNARY_KERNEL(SqrtKernel, Sqrt)

UNARY_KERNEL(ReluKernel, Relu)

}  // namespace kernel
}  // namespace inferx
