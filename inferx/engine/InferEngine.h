#pragma once

#include "inferx/common/Status.h"
#include "inferx/engine/InferSession.h"
#include "inferx/engine/pass/BufferLoweringPass.h"
#include "inferx/engine/pass/ConstantLoweringPass.h"
#include "inferx/ir/Graph.h"
#include "inferx/ir/pass/FixCastAttrPass.h"
#include "inferx/kernel/KernelRegistry.h"

namespace inferx {
namespace engine {

class InferEngine {
 public:
  StatusOr<InferSession> BuildSession(ir::Graph graph) const {
    STATUS_CHECK_RETURN(inferx::ir::FixCastAttrPass().RunOnGraph(&graph));

    STATUS_CHECK_RETURN(
        inferx::engine::ConstantLoweringPass().RunOnGraph(&graph));
    STATUS_CHECK_RETURN(
        inferx::engine::BufferLoweringPass().RunOnGraph(&graph));
    STATUS_CHECK_RETURN(
        inferx::kernel::KernelRegistry::Instance().RunOnGraph(&graph));

    return inferx::engine::InferSession(std::move(graph));
  }
};

}  // namespace engine
}  // namespace inferx
