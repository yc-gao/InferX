#pragma once

#include "inferx/kernel/impl/UnaryDispatcher.cuh"
#include "inferx/kernel/impl/math.cuh"

namespace inferx {
namespace kernel {

template <typename T>
class ReluDispatcher : public UnaryDispatcher<T, Relu> {};

}  // namespace kernel
}  // namespace inferx
