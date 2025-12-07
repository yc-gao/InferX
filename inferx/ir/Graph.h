#pragma once

#include <memory>
#include <ostream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <boost/range/adaptor/transformed.hpp>

#include "inferx/ir/Operation.h"
#include "inferx/ir/Value.h"
#include "inferx/utils/range.h"

namespace inferx {
namespace ir {

class Graph {
 public:
  Graph() = default;

  std::string GetName() const { return name_; }
  void SetName(std::string name) { name_ = std::move(name); }

  void AddInput(std::string input) { inputs_.emplace(std::move(input)); }
  void AddOutput(std::string output) { outputs_.emplace(std::move(output)); }

  template <typename T = Value, typename... Args>
  T *CreateValue(const std::string &name, Args &&...args) {
    T *val = new T(name, std::forward<Args>(args)...);
    val_storage_.emplace_back(val);
    name2val_[name] = val;
    return val;
  }
  template <typename T = Value>
  T *GetValue(const std::string &key) {
    return dynamic_cast<T *>(name2val_.at(key));
  }

  template <typename T = Operation, typename... Args>
  T *CreateOp(const std::string &name, std::string type, Args &&...args) {
    T *op = new T(name, std::move(type), std::forward<Args>(args)...);
    op_storage_.emplace_back(op);
    name2op_[name] = op;
    return op;
  }
  template <typename T = Operation>
  T *GetOp(const std::string &key) {
    return dynamic_cast<T *>(name2op_.at(key));
  }

  auto GetValues() {
    return val_storage_ |
           boost::adaptors::transformed([](auto &item) { return item.get(); }) |
           inferx::utils::to_container<std::vector<Value *>>();
  }
  auto GetOps() {
    return op_storage_ |
           boost::adaptors::transformed([](auto &item) { return item.get(); }) |
           inferx::utils::to_container<std::vector<Operation *>>();
  }

  void ReplaceAllUseWith(Value *old_val, Value *new_val) {
    new_val->SetUsers(old_val->GetUsers());
    for (Operation *op : old_val->GetUsers()) {
      op->ReplaceInput(old_val, new_val);
    }
  }

  void EliminateDeadNode();
  void TopoSort();
  void Print(std::ostream &);

 private:
  std::string name_;
  std::unordered_set<std::string> inputs_;
  std::unordered_set<std::string> outputs_;

  std::unordered_map<std::string, Value *> name2val_;
  std::unordered_map<std::string, Operation *> name2op_;

  std::vector<std::unique_ptr<Operation>> op_storage_;
  std::vector<std::unique_ptr<Value>> val_storage_;
};

}  // namespace ir
}  // namespace inferx
