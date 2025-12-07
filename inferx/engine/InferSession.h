#pragma once

#include <cstddef>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <type_traits>

#include <cuda_runtime.h>

#include "inferx/common/Status.h"
#include "inferx/ir/Graph.h"
#include "inferx/ir/Value.h"

namespace inferx {
namespace engine {

class InferSession {
 public:
  InferSession(ir::Graph);

  ir::BufferedTensorValue* GetValue(const std::string& name) {
    return graph_.GetValue<ir::BufferedTensorValue>(name);
  }

  Status BuildGraph();
  Status WarmUp(int n = 1);
  std::future<Status> ExecuteAsync();
  Status ExecuteSync();

  StatusOr<std::size_t> Profiling(int num = 100);

 private:
  template <typename T>
  using smart_ptr = std::unique_ptr<typename std::remove_pointer<T>::type,
                                    std::function<void(T)>>;

  ir::Graph graph_;

  smart_ptr<cudaStream_t> cuda_stream_;
  smart_ptr<cudaGraphExec_t> cuda_exec_;
};

}  // namespace engine
}  // namespace inferx
