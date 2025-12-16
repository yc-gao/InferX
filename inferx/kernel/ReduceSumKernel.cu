#include <cstdint>
#include <vector>

#include <cuda_fp16.h>

#include "inferx/common/Status.h"
#include "inferx/common/datatype.h"
#include "inferx/kernel/KernelExecContext.h"
#include "inferx/kernel/KernelOperation.h"
#include "inferx/kernel/KernelRegistry.h"
#include "inferx/kernel/ReduceDispatcher.cuh"

namespace inferx {
namespace kernel {

// TODO: refactor
class ReduceSumKernel : public KernelOperation {
 public:
  static std::string GetType() { return "ReduceSum.const_axes"; }

  ReduceSumKernel(std::string name, std::string optype, ir::Graph *graph,
                  ir::Operation *op)
      : KernelOperation(std::move(name), std::move(optype), graph, op) {
    axes_ = op->GetAttr<std::vector<std::int64_t>>("axes");
    keepdims_ = op->GetAttr<std::int64_t>("keepdims");
  }

  Status Execute(KernelExecContext &ctx) override {
    if (axes_.size() != 1) {
      return MakeStatus(StatusCode::kUnimplemented,
                        "%s execute failed, unsupport reduce axes %d",
                        "ReduceSumKernel", axes_.size());
    }

    ir::BufferedTensorValue *y = GetOutput<ir::BufferedTensorValue>(0);
    ir::BufferedTensorValue *x = GetInput<ir::BufferedTensorValue>(0);

    if (y->GetDtype() == DataType::FLOAT32) {
      ReduceDispatcher()(ctx.stream, x->GetBuf<float>(), y->GetBuf<float>(),
                         x->GetShape(), axes_[0], keepdims_);
    } else if (y->GetDtype() == DataType::FLOAT16) {
      ReduceDispatcher()(ctx.stream, x->GetBuf<__half>(), y->GetBuf<__half>(),
                         x->GetShape(), axes_[0], keepdims_);
    } else {
      return MakeStatus(StatusCode::kUnimplemented,
                        "%s execute failed, unsupported datatype %d",
                        "ReduceSumKernel", static_cast<int>(y->GetDtype()));
    }
    return MakeStatus();
  };

 private:
  std::vector<std::int64_t> axes_;
  std::int64_t keepdims_;
};
DECLARE_KERNEL(ReduceSumKernel)

}  // namespace kernel
}  // namespace inferx
