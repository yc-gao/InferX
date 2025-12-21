#include <cstdint>
#include <vector>

#include "inferx/common/Status.h"
#include "inferx/common/datatype.h"
#include "inferx/kernel/KernelOperation.h"
#include "inferx/kernel/KernelRegistry.h"
#include "inferx/kernel/TransposeDispatcher.cuh"

namespace inferx {
namespace kernel {

class TransposeKernel : public KernelOperation {
 public:
  static std::string GetType() { return "Transpose"; }

  TransposeKernel(std::string name, std::string optype, ir::Graph *graph,
                  ir::Operation *op)
      : KernelOperation(std::move(name), std::move(optype), graph, op) {
    perm_ = op->GetAttr<std::vector<std::int64_t>>("perm");
  }

  Status Execute(KernelExecContext &ctx) override {
    ir::BufferedTensorValue *y = GetOutput<ir::BufferedTensorValue>(0);
    ir::BufferedTensorValue *x = GetInput<ir::BufferedTensorValue>(0);

    if (y->GetDtype() == DataType::FLOAT32) {
      if (!TransposeDispatcher()(ctx.stream, x->GetBuf<float>(),
                                 y->GetBuf<float>(), x->GetShape(), perm_)) {
        return MakeStatus(
            StatusCode::kUnimplemented,
            "{} execute failed, can't find available kernel. op: '{}'",
            "TransposeKernel", GetName());
      }
    } else if (y->GetDtype() == DataType::FLOAT16) {
      if (!TransposeDispatcher()(ctx.stream, x->GetBuf<__half>(),
                                 y->GetBuf<__half>(), x->GetShape(), perm_)) {
        return MakeStatus(
            StatusCode::kUnimplemented,
            "{} execute failed, can't find available kernel. op: '{}'",
            "TransposeKernel", GetName());
      }
    } else if (y->GetDtype() == DataType::INT32) {
      if (!TransposeDispatcher()(ctx.stream, x->GetBuf<int>(), y->GetBuf<int>(),
                                 x->GetShape(), perm_)) {
        return MakeStatus(
            StatusCode::kUnimplemented,
            "{} execute failed, can't find available kernel. op: '{}'",
            "TransposeKernel", GetName());
      }
    } else {
      return MakeStatus(StatusCode::kUnimplemented,
                        "{} execute failed, unsupported datatype {}",
                        "TransposeKernel", static_cast<int>(y->GetDtype()));
    }

    return MakeStatus();
  };

 private:
  std::vector<std::int64_t> perm_;
};
DECLARE_KERNEL(TransposeKernel)

}  // namespace kernel
}  // namespace inferx
