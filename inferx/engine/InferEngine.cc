#include "inferx/engine/InferEngine.h"

#include "inferx/engine/pass/BufferLoweringPass.h"
#include "inferx/engine/pass/ConstantLoweringPass.h"
#include "inferx/ir/pass/CanonicalizePass.h"
#include "inferx/kernel/KernelRegistry.h"

namespace inferx {
namespace engine {

StatusOr<InferSession> InferEngine::BuildSession(ir::Graph graph) const {
  STATUS_CHECK_RETURN(inferx::ir::CanonicalizePass().RunOnGraph(&graph));

  STATUS_CHECK_RETURN(
      inferx::kernel::KernelRegistry::Instance().RunOnGraph(&graph));
  STATUS_CHECK_RETURN(
      inferx::engine::ConstantLoweringPass().RunOnGraph(&graph));
  STATUS_CHECK_RETURN(inferx::engine::BufferLoweringPass().RunOnGraph(&graph));

  return inferx::engine::InferSession(std::move(graph));
}

}  // namespace engine
}  // namespace inferx
