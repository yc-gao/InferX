#include <cuda_fp16.h>

#include "inferx/common/Status.h"
#include "inferx/common/datatype.h"
#include "inferx/kernel/KernelExecContext.h"
#include "inferx/kernel/KernelOperation.h"
#include "inferx/kernel/KernelRegistry.h"
#include "inferx/kernel/impl/UnaryDispatcher.cuh"
#include "inferx/kernel/impl/math.cuh"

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
        UnaryDispatcher<float, op_type>()(                                     \
            x->GetBuf<float>(), y->GetBuf<float>(), y->GetSize(), ctx.stream); \
      } else if (y->GetDtype() == DataType::FLOAT16) {                         \
        UnaryDispatcher<__half, op_type>()(x->GetBuf<__half>(),                \
                                           y->GetBuf<__half>(), y->GetSize(),  \
                                           ctx.stream);                        \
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

UNARY_KERNEL(ReluKernel, Relu)
UNARY_KERNEL(AbsKernel, Abs)

}  // namespace kernel
}  // namespace inferx
