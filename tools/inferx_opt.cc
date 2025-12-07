#include <iostream>
#include <stdexcept>
#include <vector>

#include "absl/strings/str_join.h"

#include "inferx/common/Status.h"
#include "inferx/engine/InferSession.h"
#include "inferx/engine/pass/BufferLoweringPass.h"
#include "inferx/engine/pass/ConstantLoweringPass.h"
#include "inferx/ir/Graph.h"
#include "inferx/ir/OnnxParser.h"
#include "inferx/ir/Value.h"
#include "inferx/ir/pass/FixCastAttrPass.h"
#include "inferx/kernel/KernelRegistry.h"
#include "inferx/utils/CudaAllocator.h"

int main(int argc, char* argv[]) {
  inferx::ir::Graph graph;
  inferx::ir::OnnxParser parser;
  STATUS_CHECK_THROW(parser.ParseOnnx(&graph, argv[1]), std::runtime_error);

  STATUS_CHECK_THROW(inferx::ir::FixCastAttrPass().RunOnGraph(&graph),
                     std::runtime_error);

  STATUS_CHECK_THROW(inferx::engine::ConstantLoweringPass().RunOnGraph(&graph),
                     std::runtime_error);
  STATUS_CHECK_THROW(inferx::engine::BufferLoweringPass().RunOnGraph(&graph),
                     std::runtime_error);

  STATUS_CHECK_THROW(
      inferx::kernel::KernelRegistry::Instance().RunOnGraph(&graph),
      std::runtime_error);
  // graph.Print(std::cout);

  inferx::engine::InferSession session(std::move(graph));
  STATUS_CHECK_THROW(session.BuildGraph(), std::runtime_error);
  STATUS_CHECK_THROW(session.WarmUp(10), std::runtime_error);

  inferx::ir::BufferedTensorValue* x = session.GetValue("x");
  inferx::ir::BufferedTensorValue* y = session.GetValue("y");
  std::vector<float> cpu_buf(x->GetSize(), 10);
  cpu_buf[0] = -1;
  cpu_buf[1] = 1;
  inferx::utils::CudaAllocator<> alloc;
  alloc.copy_from_cpu(x->GetBuf<float>(), cpu_buf.data(), x->GetSize());

  STATUS_CHECK_THROW(session.ExecuteSync(), std::runtime_error);

  alloc.copy_to_cpu(cpu_buf.data(), y->GetBuf<float>(), cpu_buf.size());
  std::cout << absl::StrJoin(cpu_buf, ", ") << std::endl;

  auto status_or_tm = session.Profiling(1000);
  STATUS_CHECK_THROW(status_or_tm, std::runtime_error);
  std::cout << "elapsed time " << *status_or_tm << std::endl;

  return 0;
}
