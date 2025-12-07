#pragma once

#include <algorithm>
#include <utility>

namespace inferx {
namespace utils {

template <class ForwardIt, class UnaryPred>
ForwardIt remove_if(ForwardIt first, ForwardIt last, UnaryPred p) {
  using std::swap;

  first = std::find_if(first, last, p);
  if (first != last)
    for (ForwardIt i = first; ++i != last;)
      if (!p(*i)) {
        swap(*first++, *i);
      }
  return first;
}

}  // namespace utils
}  // namespace inferx
