#pragma once

#include "inferx/common/Status.h"
#include "inferx/ir/Graph.h"
#include "inferx/ir/Operation.h"
#include "inferx/ir/Value.h"

namespace inferx {
namespace ir {

class GraphPass {
 public:
  void ReplaceWith(Operation* old_op, Operation* new_op) {
    for (Value* output : old_op->GetOutputs()) {
      output->SetOwner(new_op);
    }
    new_op->SetOutputs(old_op->GetOutputs());
    old_op->ClearOutputs();

    for (Value* input : old_op->GetInputs()) {
      input->ReplaceUser(old_op, new_op);
    }
    new_op->SetInputs(old_op->GetInputs());
    old_op->ClearInputs();
  }

  void ReplaceWith(Value* old_val, Value* new_val) {
    for (Operation* user : old_val->GetUsers()) {
      user->ReplaceInput(old_val, new_val);
    }
    new_val->SetUsers(old_val->GetUsers());
    old_val->ClearUsers();

    if (Operation* owner = old_val->GetOwner()) {
      owner->ReplaceOutput(old_val, new_val);
      new_val->SetOwner(owner);
    }
  }

  void ReplaceAllUseWith(Value* old_val, Value* new_val) {
    new_val->SetUsers(old_val->GetUsers());
    for (Operation* op : old_val->GetUsers()) {
      op->ReplaceInput(old_val, new_val);
    }
  }
  virtual Status RunOnGraph(Graph*) {
    return MakeStatus(StatusCode::kUnimplemented,
                      "GraphPass run failed, unimplemented pass function");
  }
};

}  // namespace ir
}  // namespace inferx
