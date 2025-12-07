#pragma once

#include "inferx/common/Status.h"
#include "inferx/common/datatype.h"
#include "inferx/ir/Graph.h"
#include "inferx/ir/Operation.h"
#include "inferx/ir/Pass.h"

namespace inferx {
namespace ir {

class FixCastAttrPass : public GraphPass {
 public:
  Status RunOnGraph(Graph* graph) override {
    for (Operation* op : graph->GetOps()) {
      if (op->GetType() == "Cast") {
        auto dtype = static_cast<onnx::TensorProto::DataType>(
            op->GetAttr<std::int64_t>("to"));
        op->SetAttr("to", ConvertDataType<DataType>(dtype));
      }
    }
    return MakeStatus();
  }
};

}  // namespace ir
}  // namespace inferx
