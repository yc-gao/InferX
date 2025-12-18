#pragma once

#include <cute/tensor.hpp>

#include "inferx/common/cuda.cuh"

namespace inferx {
namespace utils {

template <typename T>
class CoordChecker {
 public:
  CoordChecker(T shape) : shape_(shape) {}
  template <typename U>
  INFERX_HOST_DEVICE bool operator()(const U& c) const {
    return cute::elem_less(c, shape_);
  }

 private:
  T shape_;
};
template <typename Shape>
decltype(auto) make_coord_mask(Shape shape) {
  return cute::lazy::transform(cute::make_identity_tensor(shape),
                               CoordChecker<Shape>(shape));
}

}  // namespace utils
}  // namespace inferx
