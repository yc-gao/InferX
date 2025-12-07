#include <iostream>
#include <stdexcept>

#include "inferx/common/Status.h"
#include "inferx/ir/Graph.h"
#include "inferx/ir/OnnxParser.h"

int main(int argc, char *argv[]) {
  inferx::ir::Graph graph;
  inferx::ir::OnnxParser parser;
  STATUS_CHECK_THROW(parser.ParseOnnx(&graph, argv[1]), std::runtime_error);
  graph.Print(std::cout);
  return 0;
}
