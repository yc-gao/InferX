#pragma once

#include "inferx/common/Status.h"

namespace inferx {
namespace ir {

class Graph;
class GraphPass {
 public:
  virtual Status RunOnGraph(Graph *) = 0;
};

}  // namespace ir
}  // namespace inferx
