#include <iostream>
#include <stdexcept>

#include "inferx/common/Status.h"
#include "inferx/engine/pass/BufferLoweringPass.h"
#include "inferx/engine/pass/ConstantLoweringPass.h"
#include "inferx/ir/Graph.h"
#include "inferx/ir/OnnxParser.h"

int main(int argc, char *argv[]) {
  inferx::ir::Graph graph;
  inferx::ir::OnnxParser parser;
  STATUS_CHECK_THROW(parser.ParseOnnx(&graph, argv[1]), std::runtime_error);

  inferx::engine::ConstantLoweringPass().RunOnGraph(&graph);
  inferx::engine::BufferLoweringPass().RunOnGraph(&graph);
  return 0;
}
