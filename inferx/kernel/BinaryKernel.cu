#include <cstdint>

#include <cuda_fp16.h>

#include "inferx/common/Status.h"
#include "inferx/common/datatype.h"
#include "inferx/common/math.cuh"
#include "inferx/kernel/BinaryDispatcher.cuh"
#include "inferx/kernel/KernelOperation.h"
#include "inferx/kernel/KernelRegistry.h"

#define BINARY_KERNEL(cls, op_type)                                            \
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
      if (y->GetDtype() == DataType::FLOAT32) {                                \
        BinaryDispatcher<op_type>()(ctx.stream, x0->GetBuf<float>(),           \
                                    x0->GetShape(), x1->GetBuf<float>(),       \
                                    x1->GetShape(), y->GetBuf<float>(),        \
                                    y->GetShape());                            \
      } else if (y->GetDtype() == DataType::FLOAT16) {                         \
        BinaryDispatcher<op_type>()(ctx.stream, x0->GetBuf<__half>(),          \
                                    x0->GetShape(), x1->GetBuf<__half>(),      \
                                    x1->GetShape(), y->GetBuf<__half>(),       \
                                    y->GetShape());                            \
      } else if (y->GetDtype() == DataType::INT32) {                           \
        BinaryDispatcher<op_type>()(                                           \
            ctx.stream, x0->GetBuf<int>(), x0->GetShape(), x1->GetBuf<int>(),  \
            x1->GetShape(), y->GetBuf<int>(), y->GetShape());                  \
      } else if (y->GetDtype() == DataType::INT16) {                           \
        BinaryDispatcher<op_type>()(                                           \
            ctx.stream, x0->GetBuf<std::int16_t>(), x0->GetShape(),            \
            x1->GetBuf<std::int16_t>(), x1->GetShape(),                        \
            y->GetBuf<std::int16_t>(), y->GetShape());                         \
      } else if (y->GetDtype() == DataType::INT8) {                            \
        BinaryDispatcher<op_type>()(ctx.stream, x0->GetBuf<std::int8_t>(),     \
                                    x0->GetShape(), x1->GetBuf<std::int8_t>(), \
                                    x1->GetShape(), y->GetBuf<std::int8_t>(),  \
                                    y->GetShape());                            \
      }                                                                        \
                                                                               \
      return MakeStatus();                                                     \
    };                                                                         \
  };                                                                           \
  DECLARE_KERNEL(cls)

namespace inferx {
namespace kernel {

BINARY_KERNEL(AddKernel, Add)
BINARY_KERNEL(SubKernel, Sub)
BINARY_KERNEL(MulKernel, Mul)
BINARY_KERNEL(DivKernel, Div)

}  // namespace kernel
}  // namespace inferx
