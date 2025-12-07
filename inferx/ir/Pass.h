#pragma once

namespace inferx {
namespace ir {

class Graph;
class GraphPass {
 public:
  virtual void RunOnGraph(Graph *) = 0;
};

}  // namespace ir
}  // namespace inferx
