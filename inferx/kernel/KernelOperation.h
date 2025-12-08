#pragma once

#include <functional>
#include <memory>

#include "inferx/common/Status.h"
#include "inferx/ir/Graph.h"
#include "inferx/ir/Operation.h"
#include "inferx/kernel/KernelExecContext.h"

namespace inferx {
namespace kernel {

class KernelOperation : public ir::Operation {
 public:
  KernelOperation(std::string name, std::string optype, ir::Graph *,
                  ir::Operation *)
      : ir::Operation(std::move(name), std::move(optype)) {}

  virtual std::size_t GetWorkspaceSize() const { return 0; }
  void *GetWorkspace() { return workspace_.get(); }
  void SetWorkspace(void *buf, std::function<void(void *)> deleter) {
    workspace_ = workspace_holder(buf, std::move(deleter));
  };

  virtual Status Execute(KernelExecContext &) = 0;

 private:
  using workspace_holder = std::unique_ptr<void, std::function<void(void *)>>;
  workspace_holder workspace_;
};

}  // namespace kernel
}  // namespace inferx
