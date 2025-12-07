#include <iostream>
#include <stdexcept>

#include "inferx/common/Status.h"
#include "inferx/engine/InferSession.h"
#include "inferx/engine/pass/BufferLoweringPass.h"
#include "inferx/engine/pass/ConstantLoweringPass.h"
#include "inferx/ir/Graph.h"
#include "inferx/ir/OnnxParser.h"
#include "inferx/ir/pass/FixCastAttrPass.h"
#include "inferx/kernel/KernelRegistry.h"

int main(int argc, char *argv[]) {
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

  inferx::engine::InferSession session(std::move(graph));
  session.BuildGraph();
  session.WarmUp(10);
  session.ExecuteSync();
  return 0;
}
