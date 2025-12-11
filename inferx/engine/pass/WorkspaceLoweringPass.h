#pragma once

#include "inferx/common/Status.h"
#include "inferx/ir/Operation.h"
#include "inferx/ir/Pass.h"
#include "inferx/kernel/KernelOperation.h"
#include "inferx/utils/cuda_allocator.h"

namespace inferx {
namespace engine {

class WorkspaceLoweringPass : public ir::GraphPass {
 public:
  using Alloc = utils::cuda_allocator<>;

  Status RunOnGraph(ir::Graph* graph) override {
    for (ir::Operation* op : graph->GetOps()) {
      kernel::KernelOperation* kernel_op =
          dynamic_cast<kernel::KernelOperation*>(op);
      auto workspace_size = kernel_op->GetWorkspaceSize();
      if (workspace_size) {
        kernel_op->SetWorkspace(
            alloc_.allocate(workspace_size), [alloc = alloc_](auto p) {
              alloc.deallocate(
                  reinterpret_cast<typename Alloc::pointer_type>(p));
            });
      }
    }

    return MakeStatus();
  }

 private:
  Alloc alloc_;
};

}  // namespace engine
}  // namespace inferx
