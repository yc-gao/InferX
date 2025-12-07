#pragma once

#include "inferx/common/Status.h"
#include "inferx/ir/Graph.h"
#include "inferx/ir/Operation.h"
#include "inferx/kernel/KernelExecContext.h"

namespace inferx {
namespace kernel {

class KernelOperation : public ir::Operation {
 public:
  KernelOperation(std::string name, std::string optype, ir::Graph*,
                  ir::Operation*)
      : ir::Operation(std::move(name), std::move(optype)) {}

  virtual Status Execute(KernelExecContext&) = 0;
};

}  // namespace kernel
}  // namespace inferx
