#pragma once

#include <fstream>

#include <boost/range/adaptor/transformed.hpp>

#include "inferx/common/Status.h"
#include "inferx/common/datatype.h"
#include "inferx/ir/Graph.h"
#include "inferx/ir/Pass.h"
#include "inferx/ir/Value.h"
#include "inferx/proto/onnx.pb.h"
#include "inferx/utils/range.h"

namespace inferx {
namespace ir {

class OnnxParser : public GraphPass {
  Status ParseValueInfo(RankedTensorValue* val,
                        const onnx::ValueInfoProto& vinfo) {
    const onnx::TypeProto::Tensor& tensor_type = vinfo.type().tensor_type();
    val->SetShape(tensor_type.shape().dim() |
                  boost::adaptors::transformed(
                      [](const onnx::TensorShapeProto::Dimension& dim) {
                        return dim.has_dim_value() ? dim.dim_value() : -1;
                      }) |
                  inferx::utils::to_container<RankedTensorValue::shape_type>());
    val->SetDtype(ConvertDataType<DataType>(
        static_cast<onnx::TensorProto::DataType>(tensor_type.elem_type())));
    return MakeStatus();
  }
  Status ParseAttr(Operation* op, const onnx::AttributeProto& attr) {
    switch (attr.type()) {
      case onnx::AttributeProto::AttributeType::
          AttributeProto_AttributeType_INT: {
        op->SetAttr(attr.name(), attr.i());
        break;
      };
      case onnx::AttributeProto::AttributeType::
          AttributeProto_AttributeType_FLOAT: {
        op->SetAttr(attr.name(), attr.f());
        break;
      };
      case onnx::AttributeProto::AttributeType::
          AttributeProto_AttributeType_INTS: {
        op->SetAttr(
            attr.name(),
            attr.ints() |
                inferx::utils::to_container<std::vector<std::int64_t>>());
        break;
      };
      case onnx::AttributeProto::AttributeType::
          AttributeProto_AttributeType_FLOATS: {
        op->SetAttr(
            attr.name(),
            attr.floats() | inferx::utils::to_container<std::vector<float>>());
        break;
      };
      default:
        return MakeStatus(
            StatusCode::kUnimplemented,
            "OnnxParser parse attr failed, unsupport attr type %d",
            attr.type());
    }
    return MakeStatus();
  }

  Status ParseInput(Graph* graph, const onnx::ValueInfoProto& vinfo) {
    RankedTensorValue* val =
        graph->CreateValue<RankedTensorValue>(vinfo.name());
    STATUS_CHECK_RETURN(ParseValueInfo(val, vinfo));
    graph->AddInput(val->GetName());
    return MakeStatus();
  }

  Status ParseTensor(Graph* graph, const onnx::TensorProto& tensor) {
    ConstantTensorValue* val =
        graph->CreateValue<ConstantTensorValue>(tensor.name());

    val->SetShape(
        tensor.dims() |
        inferx::utils::to_container<ConstantTensorValue::shape_type>());
    val->SetDtype(ConvertDataType<DataType>(
        static_cast<onnx::TensorProto::DataType>(tensor.data_type())));

    char* buf = new char[tensor.raw_data().size()];
    std::memcpy(buf, tensor.raw_data().data(), tensor.raw_data().size());
    val->SetBuf(buf, [](void* buf) { delete[] reinterpret_cast<char*>(buf); });
    return MakeStatus();
  }

  Status ParseNode(Graph* graph, const onnx::NodeProto& node) {
    Operation* op = graph->CreateOp(node.name(), node.op_type());

    for (const onnx::AttributeProto& attr : node.attribute()) {
      STATUS_CHECK_RETURN(ParseAttr(op, attr));
    }
    for (const std::string& input : node.input()) {
      Value* val = graph->GetValue(input);
      val->AddUser(op);
      op->AppendInput(val);
    }
    for (const std::string& output : node.output()) {
      Value* val = graph->CreateValue(output, op);
      op->AppendOutput(val);
    }
    return MakeStatus();
  }

  Status ParseInternalTensor(Graph* graph, const onnx::ValueInfoProto& vinfo) {
    Value* old_val = graph->GetValue(vinfo.name());

    RankedTensorValue* val = graph->CreateValue<RankedTensorValue>(
        vinfo.name(), old_val->GetOwner());
    STATUS_CHECK_RETURN(ParseValueInfo(val, vinfo));

    if (auto owner = old_val->GetOwner()) {
      owner->ReplaceOutput(old_val, val);
    }
    ReplaceAllUseWith(old_val, val);
    return MakeStatus();
  }
  Status ParseOutput(Graph* graph, const onnx::ValueInfoProto& vinfo) {
    Value* old_val = graph->GetValue(vinfo.name());

    RankedTensorValue* val = graph->CreateValue<RankedTensorValue>(
        vinfo.name(), old_val->GetOwner());
    STATUS_CHECK_RETURN(ParseValueInfo(val, vinfo));
    graph->AddOutput(val->GetName());

    if (auto owner = old_val->GetOwner()) {
      owner->ReplaceOutput(old_val, val);
    }
    ReplaceAllUseWith(old_val, val);
    return MakeStatus();
  }

 public:
  Status RunOnGraph(Graph*) override {
    return MakeStatus(StatusCode::kUnreachable,
                      "OnnxParser unreachable function 'RunOnGraph'");
  }

  Status ParseOnnx(Graph* graph, const onnx::ModelProto& model_pb) {
    graph->SetName(model_pb.graph().name());
    for (auto&& vinfo : model_pb.graph().input()) {
      STATUS_CHECK_RETURN(ParseInput(graph, vinfo););
    }
    for (const auto& tensor : model_pb.graph().initializer()) {
      STATUS_CHECK_RETURN(ParseTensor(graph, tensor));
    }
    for (const auto& node : model_pb.graph().node()) {
      STATUS_CHECK_RETURN(ParseNode(graph, node));
    }
    for (const auto& vinfo : model_pb.graph().value_info()) {
      STATUS_CHECK_RETURN(ParseInternalTensor(graph, vinfo));
    }
    for (const auto& vinfo : model_pb.graph().output()) {
      STATUS_CHECK_RETURN(ParseOutput(graph, vinfo));
    }
    graph->EliminateDeadNode();
    return MakeStatus();
  }

  Status ParseOnnx(Graph* graph, const std::string& onnx_file) {
    onnx::ModelProto model_pb;
    {
      std::ifstream ifs(onnx_file);
      if (!model_pb.ParseFromIstream(&ifs)) {
        return MakeStatus(StatusCode::kUnknown,
                          "OnnxParser parse onnx failed, proto file %s",
                          onnx_file);
      }
    }
    return ParseOnnx(graph, model_pb);
  }
};

}  // namespace ir
}  // namespace inferx
