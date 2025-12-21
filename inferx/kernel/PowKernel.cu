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
  static std::string GetType() { return "Pow.const_expo"; }

  PowKernel(std::string name, std::string optype, ir::Graph *graph,
            ir::Operation *op)
      : KernelOperation(std::move(name), std::move(optype), graph, op) {
    exponent_ = op->GetAttr<float>("exponent");
  }

  Status Execute(KernelExecContext &ctx) override {
    ir::BufferedTensorValue *y = GetOutput<ir::BufferedTensorValue>(0);
    ir::BufferedTensorValue *x = GetInput<ir::BufferedTensorValue>(0);

    if (y->GetDtype() == DataType::FLOAT32) {
      UnaryDispatcher()(ctx.stream, Pow(exponent_), x->GetBuf<float>(),
                        y->GetBuf<float>(), y->GetSize());
    } else if (y->GetDtype() == DataType::FLOAT16) {
      UnaryDispatcher()(ctx.stream, Pow(exponent_), x->GetBuf<__half>(),
                        y->GetBuf<__half>(), y->GetSize());
    } else {
      return MakeStatus(StatusCode::kUnimplemented,
                        "{} execute failed, unsupported dtype {}", "PowKernel",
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
