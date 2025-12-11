#include "inferx/ir/Graph.h"

#include <algorithm>
#include <functional>
#include <ostream>
#include <unordered_map>

#include "absl/strings/str_format.h"

namespace {

template <class ForwardIt, class UnaryPred>
ForwardIt swap_remove_if(ForwardIt first, ForwardIt last, UnaryPred p) {
  using std::swap;

  first = std::find_if(first, last, p);
  if (first != last)
    for (ForwardIt i = first; ++i != last;)
      if (!p(*i)) {
        swap(*first++, *i);
      }
  return first;
}

}  // namespace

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
    {
      auto &&vals = op->GetInputs();
      active_vals.insert(vals.begin(), vals.end());
    }
    {
      auto &&vals = op->GetOutputs();
      active_vals.insert(vals.begin(), vals.end());
    }
  }

  // 3. remove dead nodes
  auto iter =
      swap_remove_if(op_storage_.begin(), op_storage_.end(),
                     [&](auto &item) { return !active_ops.count(item.get()); });
  for (auto first = iter; first != op_storage_.end(); ++first) {
    for (Value *val : (*first)->GetInputs()) {
      val->DelUser((*first).get());
    }
  }
  op_storage_.erase(iter, op_storage_.end());

  val_storage_.erase(std::remove_if(val_storage_.begin(), val_storage_.end(),
                                    [&](auto &item) {
                                      return !active_vals.count(item.get());
                                    }),
                     val_storage_.end());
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

void Graph::Print(std::ostream &os) {
  std::unordered_map<void *, int> ptr2id;
  for (void *ptr : GetValues()) {
    ptr2id[ptr] = ptr2id.size();
  }
  for (void *ptr : GetOps()) {
    ptr2id[ptr] = ptr2id.size();
  }

  os << "digraph {\n";
  for (ir::Value *val : GetValues()) {
    os << absl::StrFormat("%d [label=\"%s\", shape=\"box\"]\n", ptr2id.at(val),
                          val->ToString());
  }

  for (ir::Operation *op : GetOps()) {
    os << absl::StrFormat("%d [label=\"%s | %s\"]\n", ptr2id.at(op),
                          op->GetName(), op->GetType());
    for (ir::Value *val : op->GetInputs()) {
      os << absl::StrFormat("%d -> %d\n", ptr2id.at(val), ptr2id.at(op));
    }
    for (ir::Value *val : op->GetOutputs()) {
      os << absl::StrFormat("%d -> %d\n", ptr2id.at(op), ptr2id.at(val));
    }
  }
  os << "}";
}

}  // namespace ir
}  // namespace inferx
