#include <cuda_fp16.h>

#include "inferx/common/Status.h"
#include "inferx/common/cuda.cuh"
#include "inferx/common/math.cuh"
#include "inferx/kernel/KernelExecContext.h"
#include "inferx/kernel/KernelOperation.h"
#include "inferx/kernel/KernelRegistry.h"
#include "inferx/kernel/UnaryDispatcher.cuh"

namespace inferx {
namespace kernel {

class PowKernel : public KernelOperation {
 public:
  static std::string GetType() { return "Pow"; }

  PowKernel(std::string name, std::string optype, ir::Graph *graph,
            ir::Operation *op)
      : KernelOperation(std::move(name), std::move(optype), graph, op) {
    exponent_ = op->GetAttr<float>("exponent");
  }

  Status Execute(KernelExecContext &ctx) override {
    ir::BufferedTensorValue *y = GetOutput<ir::BufferedTensorValue>(0);
    ir::BufferedTensorValue *x = GetInput<ir::BufferedTensorValue>(0);

    if (y->GetDtype() == DataType::FLOAT32) {
      UnaryDispatcher<Pow, float, float>()(ctx.stream, x->GetBuf<float>(),
                                           y->GetBuf<float>(), y->GetSize(),
                                           exponent_);
    } else if (y->GetDtype() == DataType::FLOAT16) {
      UnaryDispatcher<Pow, __half, __half>()(ctx.stream, x->GetBuf<__half>(),
                                             y->GetBuf<__half>(), y->GetSize(),
                                             exponent_);
    } else {
      return MakeStatus(StatusCode::kUnimplemented,
                        "%s execute failed, unsupported dtype %d", "PowKernel",
                        static_cast<int>(y->GetDtype()));
    }
    return MakeStatus();
  };

 private:
  float exponent_;
};
DECLARE_KERNEL(PowKernel)

}  // namespace kernel
}  // namespace inferx
