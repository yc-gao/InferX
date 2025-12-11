#pragma once

#include <cstdint>

#include "inferx/common/Status.h"
#include "inferx/common/datatype.h"
#include "inferx/ir/Graph.h"
#include "inferx/ir/Operation.h"
#include "inferx/ir/Pass.h"
#include "inferx/ir/Value.h"

namespace inferx {
namespace ir {

class CanonicalizePass : public GraphPass {
 public:
  Status RunOnCast(Graph*, Operation* op) {
    auto dtype = static_cast<onnx::TensorProto::DataType>(
        op->GetAttr<std::int64_t>("to"));
    op->SetAttr("to", ConvertDataType<DataType>(dtype));
    return MakeStatus();
  }
  Status RunOnReduceSum(Graph*, Operation* op) {
    if (op->GetInputCount() == 2) {
      BufferedTensorValue* val = op->GetInput<BufferedTensorValue>(1);
      auto axes = *val->GetBuf<std::int64_t*>();
      op->SetAttr("axes", axes);
      op->RemoveLastInput();
      val->DelUser(op);
    }
    return MakeStatus();
  }
  Status RunOnGraph(Graph* graph) override {
    for (Operation* op : graph->GetOps()) {
      if (op->GetType() == "Cast") {
        STATUS_CHECK_RETURN(RunOnCast(graph, op));
      } else if (op->GetType() == "ReduceSum") {
        STATUS_CHECK_RETURN(RunOnReduceSum(graph, op));
      }
    }
    graph->EliminateDeadNode();
    return MakeStatus();
  }
};

}  // namespace ir
}  // namespace inferx
