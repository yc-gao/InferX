#pragma once

#include "inferx/common/Status.h"
#include "inferx/ir/Graph.h"
#include "inferx/ir/Pass.h"
#include "inferx/utils/cuda_allocator.h"

namespace inferx {
namespace engine {

class BufferLoweringPass : public ir::GraphPass {
 public:
  using Alloc = utils::cuda_allocator<>;

  Status RunOnGraph(ir::Graph *graph) override;

 private:
  Alloc alloc_;
};

}  // namespace engine
}  // namespace inferx
