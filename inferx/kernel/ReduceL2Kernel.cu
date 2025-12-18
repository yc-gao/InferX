#include <cstdint>

#include <cuda_fp16.h>

#include "inferx/common/Status.h"
#include "inferx/kernel/KernelExecContext.h"
#include "inferx/kernel/KernelOperation.h"
#include "inferx/kernel/KernelRegistry.h"
#include "inferx/kernel/ReduceDispatcher.cuh"

namespace inferx {
namespace kernel {

// TODO: refactor
class ReduceL2Kernel : public KernelOperation {
 public:
  static std::string GetType() { return "ReduceL2.const_axes"; }

  ReduceL2Kernel(std::string name, std::string optype, ir::Graph *graph,
                 ir::Operation *op)
      : KernelOperation(std::move(name), std::move(optype), graph, op) {
    axes_ = op->GetAttr<std::int64_t>("axes");
    keepdims_ = op->GetAttr<std::int64_t>("keepdims");
  }

  Status Execute(KernelExecContext &ctx) override {
    ir::BufferedTensorValue *y = GetOutput<ir::BufferedTensorValue>(0);
    ir::BufferedTensorValue *x = GetInput<ir::BufferedTensorValue>(0);

    if (y->GetDtype() == DataType::FLOAT32) {
      if (!ReduceDispatcher()(ctx.stream, x->GetBuf<float>(),
                              y->GetBuf<float>(), x->GetShape(), axes_,
                              keepdims_, inferx::Square(), inferx::Sqrt())) {
        return MakeStatus(
            StatusCode::kUnimplemented,
            "%s execute failed, can't find available kernel. op: '%s'",
            "ReduceSumKernel", GetName());
      }
    } else if (y->GetDtype() == DataType::FLOAT16) {
      if (!ReduceDispatcher()(ctx.stream, x->GetBuf<__half>(),
                              y->GetBuf<__half>(), x->GetShape(), axes_,
                              keepdims_, inferx::Square(), inferx::Sqrt())) {
        return MakeStatus(
            StatusCode::kUnimplemented,
            "%s execute failed, can't find available kernel. op: '%s'",
            "ReduceSumKernel", GetName());
      }
    } else {
      return MakeStatus(StatusCode::kUnimplemented,
                        "%s execute failed, unsupported datatype %d",
                        "ReduceSumKernel", static_cast<int>(y->GetDtype()));
    }

    return MakeStatus();
  };

 private:
  std::int64_t axes_;
  std::int64_t keepdims_;
};
DECLARE_KERNEL(ReduceL2Kernel)

}  // namespace kernel
}  // namespace inferx
