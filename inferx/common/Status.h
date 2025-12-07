#pragma once

#include <optional>

#include "absl/strings/str_format.h"

namespace inferx {

enum class StatusCode {
  kOk = 0,
  kCancelled = 1,
  kUnknown = 2,
  kInvalidArgument = 3,
  kUnimplemented = 12,
  kInternal = 13,
  kUnallocatedWorkspace,
  kUnreachable,
};

class Status {
 public:
  Status(StatusCode code, std::string msg = "")
      : code_(code), msg_(std::move(msg)) {}

  Status() : Status(StatusCode::kOk) {}

  StatusCode Code() const { return code_; }
  const std::string &Message() const { return msg_; }
  bool Ok() const { return Code() == StatusCode::kOk; }

 private:
  StatusCode code_;
  std::string msg_;
};

template <typename T>
class StatusOr {
 public:
  StatusOr(Status status) : status_(std::move(status)) {}
  StatusOr(T val) : val_(std::move(val)) {}

  StatusCode Code() const { return status_.Code(); }
  const std::string &Message() const { return status_.Message(); }
  bool Ok() const { return status_.Ok(); }

  const T &operator*() const { return *val_; }
  T &operator*() { return *val_; }
  const T *operator->() const { return val_.operator->(); }
  T *operator->() { return val_.operator->(); }

  operator Status() const { return status_; }

 private:
  Status status_;
  std::optional<T> val_;
};

inline Status MakeStatus() { return Status(); }

template <typename T>
Status MakeStatus(StatusCode code, T &&msg) {
  return Status(code, std::forward<T>(msg));
}

template <typename T, typename... Args>
Status MakeStatus(StatusCode code, T &&msg, Args &&...args) {
  return Status(
      code, absl::StrFormat(std::forward<T>(msg), std::forward<Args>(args)...));
}

}  // namespace inferx

#define STATUS_CHECK_RETURN(expr) \
  do {                            \
    const auto &__status = expr;  \
    if (!__status.Ok()) {         \
      return __status;            \
    }                             \
  } while (0)

#define STATUS_CHECK_THROW(expr, excep) \
  do {                                  \
    const auto &__status = expr;        \
    if (!__status.Ok()) {               \
      throw excep(__status.Message());  \
    }                                   \
  } while (0)
