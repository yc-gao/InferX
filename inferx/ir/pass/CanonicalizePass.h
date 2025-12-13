#pragma once

#include <cstdint>

#include <cuda_fp16.h>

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
    if (op->GetInputCount() != 2) {
      return MakeStatus();
    }
    if (ConstantTensorValue* val = op->GetInput<ConstantTensorValue>(1)) {
      auto axes = *val->GetBuf<std::int64_t*>();
      op->SetAttr("axes", axes);
      op->RemoveLastInput();
      val->DelUser(op);
      op->SetType(op->GetType() + ".const_axes");
    }
    return MakeStatus();
  }
  Status RunOnPow(Graph*, Operation* op) {
    if (op->GetInputCount() != 2) {
      return MakeStatus();
    }
    if (ConstantTensorValue* val = op->GetInput<ConstantTensorValue>(1)) {
      if (val->GetDtype() == DataType::FLOAT32) {
        auto exponent = *val->GetBuf<float>();
        op->SetAttr("exponent", exponent);
        op->RemoveLastInput();
        val->DelUser(op);
        op->SetType(op->GetType() + ".const_expo");
      } else if (val->GetDtype() == DataType::FLOAT16) {
        float exponent = *val->GetBuf<__half>();
        op->SetAttr("exponent", exponent);
        op->RemoveLastInput();
        val->DelUser(op);
        op->SetType(op->GetType() + ".const_expo");
      }
    }
    return MakeStatus();
  }
  Status RunOnGraph(Graph* graph) override {
    for (Operation* op : graph->GetOps()) {
      if (op->GetType() == "Cast") {
        STATUS_CHECK_RETURN(RunOnCast(graph, op));
      } else if (op->GetType() == "ReduceSum") {
        STATUS_CHECK_RETURN(RunOnReduceSum(graph, op));
      } else if (op->GetType() == "ReduceL2") {
        STATUS_CHECK_RETURN(RunOnReduceSum(graph, op));
      } else if (op->GetType() == "Pow") {
        STATUS_CHECK_RETURN(RunOnPow(graph, op));
      }
    }
    graph->EliminateDeadNode();
    return MakeStatus();
  }
};

}  // namespace ir
}  // namespace inferx
