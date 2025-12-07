#include "inferx/ir/Graph.h"

#include <algorithm>
#include <functional>

namespace inferx {
namespace ir {

void Graph::EliminateDeadNode() {
  // 1. get all active operations
  std::unordered_set<Operation *> active_ops;

  std::function<void(Value *)> dfs;
  dfs = [&](Value *val) {
    Operation *owner = val->GetOwner();
    if (!owner || active_ops.count(owner)) {
      return;
    }
    active_ops.insert(owner);

    for (Value *input : owner->GetInputs()) {
      dfs(input);
    }
  };

  for (auto &&output : outputs_) {
    dfs(GetValue(output));
  }

  // 2. get all active values
  std::unordered_set<Value *> active_vals;
  for (auto &input : inputs_) {
    active_vals.insert(GetValue(input));
  }
  for (Operation *op : active_ops) {
    auto &&vals = op->GetInputs();
    active_vals.insert(vals.begin(), vals.end());
  }

  // 3. remove dead nodes
  val_storage_.erase(
      std::remove_if(val_storage_.begin(), val_storage_.end(),
                     [&](auto &item) { return active_vals.count(item.get()); }),
      val_storage_.end());

  op_storage_.erase(
      std::remove_if(op_storage_.begin(), op_storage_.end(),
                     [&](auto &item) { return active_ops.count(item.get()); }),
      op_storage_.end());
}
void Graph::TopoSort() {
  // 1. sort ops
  std::unordered_map<Operation *, int> active_ops;

  std::function<void(Value *)> dfs;
  dfs = [&](Value *val) {
    Operation *owner = val->GetOwner();
    if (!owner || active_ops.count(owner)) {
      return;
    }

    for (Value *input : owner->GetInputs()) {
      dfs(input);
    }
    active_ops[owner] = active_ops.size();
  };

  for (auto &&output : outputs_) {
    dfs(GetValue(output));
  }
  std::sort(op_storage_.begin(), op_storage_.end(), [&](auto &a, auto &b) {
    return active_ops.at(a.get()) < active_ops.at(b.get());
  });

  // 2. sort vals
  std::unordered_map<Value *, int> active_vals;
  for (auto &input : inputs_) {
    active_vals[GetValue(input)] = active_vals.size();
  }
  for (auto &op : op_storage_) {
    for (Value *output : op->GetOutputs()) {
      active_vals[output] = active_vals.size();
    }
  }
  std::sort(val_storage_.begin(), val_storage_.end(), [&](auto &a, auto &b) {
    return active_vals.at(a.get()) < active_vals.at(b.get());
  });
}

} // namespace ir
} // namespace inferx
