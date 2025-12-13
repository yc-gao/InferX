#include <cuda_fp16.h>
#include <nvbench/nvbench.cuh>

#include "inferx/common/math.cuh"
#include "inferx/kernel/BinaryDispatcher.cuh"
#include "inferx/utils/device_vector.h"

template <typename T>
void add_bench(nvbench::state& state, nvbench::type_list<T>) {
  const auto elem_size = state.get_int64("ElemSize");

  inferx::utils::device_vector<T> vec_a(elem_size);
  inferx::utils::device_vector<T> vec_b(elem_size);
  inferx::utils::device_vector<T> vec_c(elem_size);

  state.collect_cupti_metrics();
  state.add_global_memory_reads<T>(elem_size * 2);
  state.add_global_memory_writes<T>(elem_size);
  state.exec([&](nvbench::launch& launch) {
    inferx::kernel::BinaryDispatcher()(launch.get_stream(), inferx::Add(),
                                       vec_a.data(), {elem_size}, vec_b.data(),
                                       {elem_size}, vec_c.data(), {elem_size});
  });
}
NVBENCH_BENCH_TYPES(add_bench,
                    NVBENCH_TYPE_AXES(nvbench::type_list<__half, float>))
    .add_int64_axis("ElemSize", {1ul << 20, 1ul << 30});

template <typename T>
void equal_bench(nvbench::state& state, nvbench::type_list<T>) {
  const auto elem_size = state.get_int64("ElemSize");

  inferx::utils::device_vector<T> vec_a(elem_size);
  inferx::utils::device_vector<T> vec_b(elem_size);
  inferx::utils::device_vector<bool> vec_c(elem_size);

  state.collect_cupti_metrics();
  state.add_global_memory_reads<T>(elem_size * 2);
  state.add_global_memory_writes<bool>(elem_size);
  state.exec([&](nvbench::launch& launch) {
    inferx::kernel::BinaryDispatcher()(launch.get_stream(), inferx::Equal(),
                                       vec_a.data(), {elem_size}, vec_b.data(),
                                       {elem_size}, vec_c.data(), {elem_size});
  });
}
NVBENCH_BENCH_TYPES(equal_bench,
                    NVBENCH_TYPE_AXES(nvbench::type_list<__half, float>))
    .add_int64_axis("ElemSize", {1ul << 20, 1ul << 30});

void and_bench(nvbench::state& state) {
  const auto elem_size = state.get_int64("ElemSize");

  inferx::utils::device_vector<bool> vec_a(elem_size);
  inferx::utils::device_vector<bool> vec_b(elem_size);
  inferx::utils::device_vector<bool> vec_c(elem_size);

  state.collect_cupti_metrics();
  state.add_global_memory_reads<bool>(elem_size * 2);
  state.add_global_memory_writes<bool>(elem_size);
  state.exec([&](nvbench::launch& launch) {
    inferx::kernel::BinaryDispatcher()(launch.get_stream(), inferx::And(),
                                       vec_a.data(), {elem_size}, vec_b.data(),
                                       {elem_size}, vec_c.data(), {elem_size});
  });
}
NVBENCH_BENCH(and_bench).add_int64_axis("ElemSize", {1ul << 20, 1ul << 30});
