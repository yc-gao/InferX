#pragma once

#include "inferx/common/Status.h"
#include "inferx/ir/Graph.h"
#include "inferx/ir/Operation.h"
#include "inferx/ir/Value.h"

namespace inferx {
namespace ir {

class GraphPass {
 public:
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
