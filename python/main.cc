#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include <pybind11/pybind11.h>

#include "inferx/common/Status.h"
#include "inferx/engine/InferEngine.h"
#include "inferx/engine/InferSession.h"
#include "inferx/ir/Graph.h"
#include "inferx/ir/OnnxParser.h"

class Buffer {
 public:
  Buffer(void* ptr, std::size_t size) : ptr_(ptr), size_(size) {}

  void* get_ptr() { return ptr_; }
  std::size_t get_size() { return size_; }

 private:
  void* ptr_;
  std::size_t size_;
};

class InferSession {
 public:
  InferSession(inferx::engine::InferSession sess) : sess_(std::move(sess)) {}

  Buffer get_buf(const std::string& name) {
    auto val = sess_.GetValue(name);
    Buffer buf = {.buf = reinterpret_cast<std::int8_t*>(val->GetBuf()),
                  .size = val->GetByteSize()};
    return buf;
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

namespace py = pybind11;
PYBIND11_MODULE(py_inferx, m, py::mod_gil_not_used()) {
  py::class_<InferEngine>(m, "InferEngine")
      .def(py::init<>())
      .def("load_onnx", &InferEngine::load_onnx);

  py::class_<InferSession>(m, "InferSession")
      .def("get_buf", &InferSession::get_buf)
      .def("execute_sync", &InferSession::execute_sync);

  py::class_<Buffer>(m, "Buffer")
      .def("get_ptr", &Buffer::get_ptr)
      .def("get_size", &Buffer::get_size);
}
