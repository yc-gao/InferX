#include <iostream>
#include <stdexcept>

#include "inferx/common/Status.h"
#include "inferx/ir/Graph.h"
#include "inferx/ir/OnnxParser.h"

int main(int argc, char *argv[]) {
  inferx::ir::Graph graph;
  STATUS_CHECK_THROW(inferx::ir::OnnxParser::ParseOnnx(&graph, argv[1]),
                     std::runtime_error);
  graph.Print(std::cout);
  return 0;
}
