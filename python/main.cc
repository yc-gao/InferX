#include <cstdint>
#include <memory>
#include <string>

#include <cuda_runtime.h>
#include <fmt/base.h>
#include <pybind11/pybind11.h>

#include "inferx/common/Status.h"
#include "inferx/engine/InferEngine.h"
#include "inferx/engine/InferSession.h"
#include "inferx/ir/Graph.h"
#include "inferx/ir/OnnxParser.h"

namespace py = pybind11;

class InferSession {
 public:
  InferSession(inferx::engine::InferSession sess) : sess_(std::move(sess)) {}

  void set_value(const std::string& name, py::int_ buf) {
    auto val = sess_.GetValue(name);
    if (auto status =
            cudaMemcpy(val->GetBuf(),
                       reinterpret_cast<void const*>(buf.cast<std::uint64_t>()),
                       val->GetByteSize(), cudaMemcpyDeviceToDevice);
        status != cudaSuccess) {
      throw std::runtime_error(fmt::format("InferSession set value failed, {}",
                                           cudaGetErrorString(status))

      );
    }
  }

  void fetch_value(const std::string& name, py::int_ buf) {
    auto val = sess_.GetValue(name);
    if (auto status = cudaMemcpy(
            reinterpret_cast<void*>(buf.cast<std::uint64_t>()), val->GetBuf(),
            val->GetByteSize(), cudaMemcpyDeviceToDevice);
        status != cudaSuccess) {
      throw std::runtime_error(fmt::format(
          "InferSession fetch value failed, {}", cudaGetErrorString(status))

      );
    }
  }

  void execute_sync() {
    STATUS_CHECK_THROW(sess_.ExecuteSync(), std::runtime_error);
  }

 private:
  inferx::engine::InferSession sess_;
};

class InferEngine {
 public:
  InferEngine() = default;

  std::unique_ptr<InferSession> load_onnx(const std::string& onnx_model) {
    inferx::ir::Graph graph;
    inferx::ir::OnnxParser parser;
    STATUS_CHECK_THROW(parser.ParseOnnx(&graph, onnx_model),
                       std::runtime_error);

    inferx::engine::InferEngine engine;
    auto session = engine.BuildSession(std::move(graph));
    STATUS_CHECK_THROW(session, std::runtime_error);
    STATUS_CHECK_THROW(session->BuildGraph(), std::runtime_error);
    return std::make_unique<InferSession>(std::move(*session));
  }
};

PYBIND11_MODULE(py_inferx, m, py::mod_gil_not_used()) {
  py::class_<InferEngine>(m, "InferEngine")
      .def(py::init<>())
      .def("load_onnx", &InferEngine::load_onnx);

  py::class_<InferSession>(m, "InferSession")
      .def("set_value", &InferSession::set_value)
      .def("fetch_value", &InferSession::fetch_value)
      .def("execute_sync", &InferSession::execute_sync);
}
