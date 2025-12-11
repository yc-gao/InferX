#pragma once

#include "inferx/common/Status.h"
#include "inferx/ir/Graph.h"
#include "inferx/ir/Pass.h"
#include "inferx/ir/Value.h"
#include "inferx/utils/cuda_allocator.h"

namespace inferx {
namespace engine {

class BufferLoweringPass : public ir::GraphPass {
 public:
  using Alloc = utils::cuda_allocator<>;

  Status RunOnGraph(ir::Graph* graph) override {
    bool flag = false;
    for (ir::Value* val : graph->GetValues()) {
      if (typeid(*val) != typeid(ir::RankedTensorValue)) {
        continue;
      }
      flag = true;
      ir::RankedTensorValue* ranked_val =
          static_cast<ir::RankedTensorValue*>(val);

      ir::BufferedTensorValue* new_val =
          graph->CreateValue<ir::BufferedTensorValue>(ranked_val->GetName());
      new_val->SetDtype(ranked_val->GetDtype());
      new_val->SetShape(ranked_val->GetShape());
      new_val->SetBuf(
          alloc_.allocate(ranked_val->GetByteSize()), [alloc = alloc_](auto p) {
            alloc.deallocate(reinterpret_cast<typename Alloc::pointer_type>(p));
          });
      ReplaceWith(val, new_val);
    }

    if (flag) {
      graph->EliminateDeadNode();
    }
    return MakeStatus();
  }

 private:
  Alloc alloc_;
};

}  // namespace engine
}  // namespace inferx
