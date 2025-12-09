#pragma once

#include "inferx/common/Status.h"
#include "inferx/engine/InferSession.h"
#include "inferx/ir/Graph.h"

namespace inferx {
namespace engine {

class InferEngine {
 public:
  StatusOr<InferSession> BuildSession(ir::Graph graph) const;
};

}  // namespace engine
}  // namespace inferx
