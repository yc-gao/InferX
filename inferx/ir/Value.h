#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <vector>

#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"

#include "inferx/common/datatype.h"

namespace inferx {
namespace ir {

class Operation;
class Value {
 public:
  Value(std::string name, Operation *owner = nullptr)
      : name_(std::move(name)), owner_(owner) {}

  std::string GetName() const { return name_; }
  void SetName(std::string name) { name_ = std::move(name); }

  Operation *GetOwner() { return owner_; }
  void SetOwner(Operation *owner) { owner_ = owner; }

  auto GetUsers() { return users_; }
  void SetUsers(std::set<Operation *> users) { users_ = std::move(users); }

  void AddUser(Operation *user) { users_.insert(user); }
  template <typename T>
  void AddUsers(T &&users) {
    users_.insert(users.begin(), users.end());
  }
  void DelUser(Operation *user) { users_.erase(user); }
  void ReplaceUser(Operation *old_user, Operation *new_user) {
    DelUser(old_user);
    AddUser(new_user);
  }
  void ClearUsers() { users_.clear(); }

  auto GetUserCount() const { return users_.size(); }

  virtual std::string ToString() const { return name_; }

 private:
  std::string name_;
  Operation *owner_;
  std::set<Operation *> users_;
};

class RankedTensorValue : public Value {
 public:
  using dim_type = std::int64_t;
  using shape_type = std::vector<dim_type>;

  using Value::Value;

  auto GetDtype() const { return dtype_; }
  void SetDtype(DataType dtype) { dtype_ = dtype; }

  auto GetShape() const { return shape_; }
  void SetShape(shape_type shape) { shape_ = std::move(shape); }

  auto GetSize() const {
    return std::reduce(shape_.begin(), shape_.end(), 1,
                       std::multiplies<dim_type>());
  }
  auto GetByteSize() const { return GetSize() * inferx::GetByteSize(dtype_); }

  std::string ToString() const override {
    return absl::StrFormat("%s %sx%s", GetName(), absl::StrJoin(shape_, "x"),
                           inferx::ToString(dtype_));
  }

 private:
  DataType dtype_;
  shape_type shape_;
};

class BufferedTensorValue : public RankedTensorValue {
 public:
  using RankedTensorValue::RankedTensorValue;

  virtual void *GetBuf() = 0;
  template <typename T>
  T *GetBuf() {
    return reinterpret_cast<T *>(GetBuf());
  }
};

class ConstantTensorValue : public BufferedTensorValue {
 public:
  using value_type = void;
  using pointer_type = value_type *;
  using deleter_type = std::function<void(pointer_type)>;
  using smart_pointer = std::unique_ptr<value_type, deleter_type>;

  using BufferedTensorValue::BufferedTensorValue;
  using BufferedTensorValue::GetBuf;

  void *GetBuf() override { return buf_.get(); }
  void SetBuf(smart_pointer buf) { buf_ = std::move(buf); }
  void SetBuf(void *buf, deleter_type deleter) {
    SetBuf(smart_pointer(buf, std::move(deleter)));
  }

 private:
  smart_pointer buf_;
};

}  // namespace ir
}  // namespace inferx
