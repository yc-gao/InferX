#include "inferx/engine/InferSession.h"

#include <chrono>
#include <cstddef>
#include <future>
#include <unordered_map>
#include <vector>

#include <boost/range/adaptor/filtered.hpp>
#include <boost/range/adaptor/transformed.hpp>
#include <gsl/util>

#include "inferx/common/Status.h"
#include "inferx/ir/Operation.h"
#include "inferx/kernel/KernelExecContext.h"
#include "inferx/kernel/KernelOperation.h"
#include "inferx/utils/range.h"

#define CUDA_CHECK_RETURN(expr, msg)                       \
  do {                                                     \
    auto status = expr;                                    \
    if (status != cudaSuccess) {                           \
      return MakeStatus(StatusCode::kInternal, msg ", %s", \
                        cudaGetErrorString(status));       \
    }                                                      \
  } while (0)

#define CUDA_CHECK_THROW(expr, msg, excep)                                  \
  do {                                                                      \
    auto status = expr;                                                     \
    if (status != cudaSuccess) {                                            \
      throw excep(absl::StrFormat(msg ", %s", cudaGetErrorString(status))); \
    }                                                                       \
  } while (0)

namespace inferx {
namespace engine {

InferSession::InferSession(ir::Graph graph) : graph_(std::move(graph)) {
  {
    cudaStream_t stream;
    CUDA_CHECK_THROW(cudaStreamCreate(&stream),
                     "InferSession create cuda stream failed",
                     std::runtime_error);
    cuda_stream_ = smart_ptr<cudaStream_t>(
        stream, [](cudaStream_t ptr) { cudaStreamDestroy(ptr); });
  }
}

Status InferSession::BuildGraph() {
  kernel::KernelExecContext ctx = {.stream = cuda_stream_.get()};

  cudaGraph_t cuda_graph;
  CUDA_CHECK_RETURN(cudaGraphCreate(&cuda_graph, 0),
                    "InferSession create cuda graph failed");
  auto _ = gsl::finally([cuda_graph]() { cudaGraphDestroy(cuda_graph); });

  std::unordered_map<ir::Operation *, cudaGraphNode_t> op2node;
  for (ir::Operation *op : graph_.GetOps()) {
    cudaGraph_t child_graph;
    CUDA_CHECK_RETURN(
        cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeGlobal),
        "InferSession capture stream failed");
    STATUS_CHECK_RETURN(
        dynamic_cast<kernel::KernelOperation *>(op)->Execute(ctx));
    CUDA_CHECK_RETURN(cudaStreamEndCapture(ctx.stream, &child_graph),
                      "InferSession end capture stream failed");
    auto _ = gsl::finally([child_graph]() { cudaGraphDestroy(child_graph); });

    auto dep_nodes =
        op->GetInputs() |
        boost::adaptors::transformed([](auto val) { return val->GetOwner(); }) |
        boost::adaptors::filtered([](auto op) { return bool(op); }) |
        boost::adaptors::transformed(
            [&](ir::Operation *op) { return op2node.at(op); }) |
        inferx::utils::to_container<std::vector<cudaGraphNode_t>>();

    cudaGraphNode_t new_node;
    CUDA_CHECK_RETURN(
        cudaGraphAddChildGraphNode(&new_node, cuda_graph, dep_nodes.data(),
                                   dep_nodes.size(), child_graph),
        "InferSession add child graph failed");
    op2node[op] = new_node;
  }

  if (cuda_exec_) {
    CUDA_CHECK_RETURN(
        cudaGraphExecUpdate(cuda_exec_.get(), cuda_graph, nullptr),
        "InferSession update graph failed");
  } else {
    cudaGraphExec_t graph_exec;
    CUDA_CHECK_RETURN(cudaGraphInstantiate(&graph_exec, cuda_graph, 0),
                      "InferSession instantiate graph failed");
    cuda_exec_ = smart_ptr<cudaGraphExec_t>(
        graph_exec, [](cudaGraphExec_t ptr) { cudaGraphExecDestroy(ptr); });
  }
  return MakeStatus();
}

Status InferSession::WarmUp(int n) {
  while (n--) {
    CUDA_CHECK_RETURN(cudaGraphLaunch(cuda_exec_.get(), cuda_stream_.get()),
                      "InferSession warmup failed");
  }
  CUDA_CHECK_RETURN(cudaStreamSynchronize(cuda_stream_.get()),
                    "InferSession warmup failed");
  return MakeStatus();
}

std::future<Status> InferSession::ExecuteAsync() {
  auto launch_status = [this]() {
    CUDA_CHECK_RETURN(cudaGraphLaunch(cuda_exec_.get(), cuda_stream_.get()),
                      "InferSession ExecuteAsync failed");
    return MakeStatus();
  }();
  if (!launch_status.Ok()) {
    std::promise<Status> promise;
    promise.set_value(launch_status);
    return promise.get_future();
  }

  return std::async(std::launch::deferred, [this]() {
    CUDA_CHECK_RETURN(cudaStreamSynchronize(cuda_stream_.get()),
                      "InferSession ExecuteAsync failed");
    return MakeStatus();
  });
}

Status InferSession::ExecuteSync() { return ExecuteAsync().get(); }

StatusOr<std::size_t> InferSession::Profiling(int num) {
  auto start = std::chrono::steady_clock::now();
  while (num--) {
    CUDA_CHECK_RETURN(cudaGraphLaunch(cuda_exec_.get(), cuda_stream_.get()),
                      "InferSession profiling failed");
  }
  CUDA_CHECK_RETURN(cudaStreamSynchronize(cuda_stream_.get()),
                    "InferSession profiling failed");
  auto end = std::chrono::steady_clock::now();
  return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
      .count();
}

}  // namespace engine
}  // namespace inferx
