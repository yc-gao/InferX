#include <cuda_fp16.h>
#include <nvbench/nvbench.cuh>

#include "inferx/common/math.cuh"
#include "inferx/kernel/ReduceDispatcher.cuh"
#include "inferx/utils/device_vector.h"

template <typename T>
void last_dim_reduce_bench(nvbench::state& state, nvbench::type_list<T>) {
  bool keepdims = state.get_int64("keepdims");
  auto n = state.get_int64("n");
  auto m = state.get_int64("m");

  inferx::utils::device_vector<T> vec_s(m * n);
  inferx::utils::device_vector<T> vec_d(keepdims ? m * n : m);

  state.collect_cupti_metrics();
  state.add_global_memory_reads<T>(vec_s.size());
  state.add_global_memory_writes<T>(vec_d.size());
  state.exec([&](nvbench::launch& launch) {
    inferx::kernel::ReduceDispatcher<T>()(launch.get_stream(), vec_s.data(),
                                          vec_d.data(), {m, 1, n}, 2, keepdims);
  });
}
NVBENCH_BENCH_TYPES(last_dim_reduce_bench,
                    NVBENCH_TYPE_AXES(nvbench::type_list<__half, float>))
    .add_int64_axis("keepdims", {0, 1})
    .add_int64_axis("n", {1, 2, 4, 32, 64, 128})
    .add_int64_axis("m", {1024 * 1024});
