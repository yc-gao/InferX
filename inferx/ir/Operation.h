#pragma once

#include <algorithm>
#include <any>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace inferx {
namespace ir {

class Value;
class Operation {
 public:
  virtual ~Operation() = default;

  Operation(std::string name, std::string type)
      : name_(std::move(name)), type_(std::move(type)) {}

  std::string GetName() const { return name_; }
  void SetName(std::string name) { name_ = std::move(name); }

  std::string GetType() const { return type_; }
  void SetType(std::string type) { type_ = std::move(type); }

  auto GetAttrs() const { return attrs_; }
  void SetAttrs(std::unordered_map<std::string, std::any> attrs) {
    attrs_ = std::move(attrs);
  }

  template <typename T = std::any>
  T GetAttr(const std::string &key) {
    if constexpr (std::is_same_v<T, std::any>) {
      return attrs_.at(key);
    } else {
      return std::any_cast<T>(attrs_.at(key));
    }
  }
  template <typename T>
  void SetAttr(std::string key, T &&val) {
    attrs_.emplace(std::move(key), std::forward<T>(val));
  }

  auto GetInputs() { return inputs_; }
  void SetInputs(std::vector<Value *> inputs) { inputs_ = std::move(inputs); }

  void AppendInput(Value *val) { inputs_.push_back(val); }
  template <typename T = Value>
  T *GetInput(int pos) {
    return dynamic_cast<T *>(inputs_[pos]);
  }
  void ReplaceInput(Value *old_val, Value *new_val) {
    std::replace(inputs_.begin(), inputs_.end(), old_val, new_val);
  }
  void RemoveLastInput() { inputs_.pop_back(); }
  void ClearInputs() { inputs_.clear(); }
  auto GetInputCount() const { return inputs_.size(); }

  auto GetOutputs() { return outputs_; }
  void SetOutputs(std::vector<Value *> outputs) {
    outputs_ = std::move(outputs);
  }

  void AppendOutput(Value *val) { outputs_.push_back(val); }
  template <typename T = Value>
  T *GetOutput(int pos) {
    return dynamic_cast<T *>(outputs_[pos]);
  }
  void ReplaceOutput(Value *old_val, Value *new_val) {
    std::replace(outputs_.begin(), outputs_.end(), old_val, new_val);
  }
  void RemoveLastOutput() { outputs_.pop_back(); }
  void ClearOutputs() { outputs_.clear(); }
  auto GetOutputCount() const { return outputs_.size(); }

 private:
  std::string name_;
  std::string type_;
  std::unordered_map<std::string, std::any> attrs_;

  std::vector<Value *> inputs_;
  std::vector<Value *> outputs_;
};

}  // namespace ir
}  // namespace inferx
