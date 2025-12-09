#pragma once

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>

#include <absl/strings/str_format.h>

#include "inferx/proto/onnx.pb.h"

namespace inferx {

enum class DataType {
  UNDEFINED,
  INT8,
  INT16,
  INT32,
  INT64,
  UINT8,
  UINT16,
  UINT32,
  UINT64,
  FLOAT8,
  FLOAT16,
  FLOAT32,
  FLOAT64,
  BOOL,
};

inline std::size_t GetByteSize(DataType dtype) {
  static std::array dtype2size = {0, 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1};
  return dtype2size[static_cast<int>(dtype)];
}
inline std::string ToString(DataType dtype) {
  static std::array dtype2str = {"undefined", "i8",  "i16", "i32", "i64",
                                 "u8",        "u16", "u32", "u64", "f8",
                                 "f16",       "f32", "f64", "bool"};
  return dtype2str[static_cast<int>(dtype)];
}

template <typename T>
T ConvertDataType(onnx::TensorProto::DataType dtype);

template <>
inline DataType ConvertDataType<DataType>(onnx::TensorProto::DataType dtype) {
  switch (dtype) {
    case onnx::TensorProto::DataType::TensorProto_DataType_INT8:
      return DataType::INT8;
      break;
    case onnx::TensorProto::DataType::TensorProto_DataType_INT16:
      return DataType::INT16;
      break;
    case onnx::TensorProto::DataType::TensorProto_DataType_INT32:
      return DataType::INT32;
      break;
    case onnx::TensorProto::DataType::TensorProto_DataType_INT64:
      return DataType::INT64;
      break;

    case onnx::TensorProto::DataType::TensorProto_DataType_UINT8:
      return DataType::UINT8;
      break;
    case onnx::TensorProto::DataType::TensorProto_DataType_UINT16:
      return DataType::UINT16;
      break;
    case onnx::TensorProto::DataType::TensorProto_DataType_UINT32:
      return DataType::UINT32;
      break;
    case onnx::TensorProto::DataType::TensorProto_DataType_UINT64:
      return DataType::UINT64;
      break;

    case onnx::TensorProto::DataType::TensorProto_DataType_FLOAT8E8M0:
      return DataType::FLOAT8;
      break;
    case onnx::TensorProto::DataType::TensorProto_DataType_FLOAT16:
      return DataType::FLOAT16;
      break;
    case onnx::TensorProto::DataType::TensorProto_DataType_FLOAT:
      return DataType::FLOAT32;
      break;
    case onnx::TensorProto::DataType::TensorProto_DataType_DOUBLE:
      return DataType::FLOAT64;
      break;

    case onnx::TensorProto::DataType::TensorProto_DataType_BOOL:
      return DataType::BOOL;
      break;
    default:
      throw std::runtime_error(
          absl::StrFormat("Unsupported onnx datatype %d", dtype));
  }
}

}  // namespace inferx
