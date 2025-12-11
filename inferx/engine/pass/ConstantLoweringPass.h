#pragma once

#include "inferx/common/Status.h"
#include "inferx/ir/Graph.h"
#include "inferx/ir/Pass.h"
#include "inferx/ir/Value.h"
#include "inferx/utils/cuda_allocator.h"

namespace inferx {
namespace engine {

class ConstantLoweringPass : public ir::GraphPass {
 public:
  using Alloc = utils::cuda_allocator<>;

  Status RunOnGraph(ir::Graph* graph) override {
    for (ir::Value* val : graph->GetValues()) {
      if (typeid(*val) != typeid(ir::ConstantTensorValue)) {
        continue;
      }

      ir::ConstantTensorValue* constant_val =
          static_cast<ir::ConstantTensorValue*>(val);
      typename Alloc::pointer_type buf =
          alloc_.allocate(constant_val->GetByteSize());
      alloc_.copy_from_cpu(buf, constant_val->GetBuf(),
                           constant_val->GetByteSize());
      constant_val->SetBuf(buf, [alloc = alloc_](auto p) {
        alloc.deallocate(reinterpret_cast<typename Alloc::pointer_type>(p));
      });
    }

    return MakeStatus();
  }

 private:
  Alloc alloc_;
};

}  // namespace engine
}  // namespace inferx
