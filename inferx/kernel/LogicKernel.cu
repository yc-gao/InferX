#include <cstdint>

#include <cuda_fp16.h>

#include "inferx/common/Status.h"
#include "inferx/common/datatype.h"
#include "inferx/common/math.cuh"
#include "inferx/kernel/BinaryDispatcher.cuh"
#include "inferx/kernel/KernelOperation.h"
#include "inferx/kernel/KernelRegistry.h"

#define LOGIC_KERNEL(cls, op_type)                                             \
  class cls : public KernelOperation {                                         \
   public:                                                                     \
    static std::string GetType() { return #op_type; }                          \
                                                                               \
    using KernelOperation::KernelOperation;                                    \
                                                                               \
    Status Execute(KernelExecContext &ctx) override {                          \
      ir::BufferedTensorValue *y = GetOutput<ir::BufferedTensorValue>(0);      \
      ir::BufferedTensorValue *x0 = GetInput<ir::BufferedTensorValue>(0);      \
      ir::BufferedTensorValue *x1 = GetInput<ir::BufferedTensorValue>(1);      \
                                                                               \
      if (x0->GetDtype() == DataType::FLOAT32) {                               \
        BinaryDispatcher<op_type>()(ctx.stream, x0->GetBuf<float>(),           \
                                    x0->GetShape(), x1->GetBuf<float>(),       \
                                    x1->GetShape(), y->GetBuf<bool>(),         \
                                    y->GetShape());                            \
      } else if (x0->GetDtype() == DataType::FLOAT16) {                        \
        BinaryDispatcher<op_type>()(ctx.stream, x0->GetBuf<__half>(),          \
                                    x0->GetShape(), x1->GetBuf<__half>(),      \
                                    x1->GetShape(), y->GetBuf<bool>(),         \
                                    y->GetShape());                            \
      } else if (x0->GetDtype() == DataType::INT32) {                          \
        BinaryDispatcher<op_type>()(                                           \
            ctx.stream, x0->GetBuf<int>(), x0->GetShape(), x1->GetBuf<int>(),  \
            x1->GetShape(), y->GetBuf<bool>(), y->GetShape());                 \
      } else if (x0->GetDtype() == DataType::INT16) {                          \
        BinaryDispatcher<op_type>()(                                           \
            ctx.stream, x0->GetBuf<std::int16_t>(), x0->GetShape(),            \
            x1->GetBuf<std::int16_t>(), x1->GetShape(), y->GetBuf<bool>(),     \
            y->GetShape());                                                    \
      } else if (x0->GetDtype() == DataType::INT8) {                           \
        BinaryDispatcher<op_type>()(ctx.stream, x0->GetBuf<std::int8_t>(),     \
                                    x0->GetShape(), x1->GetBuf<std::int8_t>(), \
                                    x1->GetShape(), y->GetBuf<bool>(),         \
                                    y->GetShape());                            \
      } else if (x0->GetDtype() == DataType::BOOL) {                           \
        BinaryDispatcher<op_type>()(ctx.stream, x0->GetBuf<bool>(),            \
                                    x0->GetShape(), x1->GetBuf<bool>(),        \
                                    x1->GetShape(), y->GetBuf<bool>(),         \
                                    y->GetShape());                            \
      }                                                                        \
                                                                               \
      return MakeStatus();                                                     \
    };                                                                         \
  };                                                                           \
  DECLARE_KERNEL(cls)

namespace inferx {
namespace kernel {

LOGIC_KERNEL(EqualKernel, Equal)
LOGIC_KERNEL(LessjKernel, Less)
LOGIC_KERNEL(GreaterKernel, Greater)
LOGIC_KERNEL(AndKernel, And)
LOGIC_KERNEL(OrKernel, Or)

}  // namespace kernel
}  // namespace inferx
