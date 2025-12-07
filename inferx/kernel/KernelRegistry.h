#pragma once

#include <stdexcept>
#include <unordered_map>

#include "absl/strings/str_format.h"

#include "inferx/common/Status.h"
#include "inferx/ir/Graph.h"
#include "inferx/ir/Operation.h"
#include "inferx/ir/Pass.h"

namespace inferx {
namespace kernel {

class KernelRegistry : public inferx::ir::GraphPass {
 public:
  class KernelRegister {
   public:
    virtual ir::Operation* CreateOp(ir::Graph*, ir::Operation*) const = 0;
  };

  template <typename T>
  class KernelRegisterImpl : public KernelRegister {
   public:
    ir::Operation* CreateOp(ir::Graph* graph,
                            ir::Operation* op) const override {
      return graph->CreateOp<T>(op->GetName(), op->GetType(), graph, op);
    }
  };

  Status RunOnGraph(ir::Graph* graph) override {
    for (ir::Operation* op : graph->GetOps()) {
      ir::Operation* new_op =
          register_mapping_.at(op->GetType())->CreateOp(graph, op);
      ReplaceWith(op, new_op);
    }
    graph->EliminateDeadNode();
    return MakeStatus();
  };

  static KernelRegistry& Instance();
  template <typename T>
  void AddKernelRegister(std::string op_type) {
    static KernelRegisterImpl<T> kernel_register;
    if (!register_mapping_.emplace(op_type, &kernel_register).second) {
      throw std::runtime_error(absl::StrFormat(
          "KernelRegister add register failed, optype: %s, cls: %s", op_type,
          typeid(T).name()));
    }
  }

 private:
  std::unordered_map<std::string, KernelRegister*> register_mapping_;
};

}  // namespace kernel
}  // namespace inferx

#define DECLARE_KERNEL_FUNC_NAME(counter) kernel_register_##counter
#define __DECLARE_KERNEL(kernel_cls, op_type, counter) \
  static void DECLARE_KERNEL_FUNC_NAME(counter)()      \
      __attribute__((constructor));                    \
  void DECLARE_KERNEL_FUNC_NAME(counter)() {           \
    ::inferx::kernel::KernelRegistry::Instance()       \
        .AddKernelRegister<kernel_cls>(op_type);       \
  }
#define _DECLARE_KERNEL(kernel_cls, op_type) \
  __DECLARE_KERNEL(kernel_cls, op_type, __COUNTER__)

#define DECLARE_KERNEL(kernel_cls) \
  _DECLARE_KERNEL(kernel_cls, kernel_cls::GetType())
