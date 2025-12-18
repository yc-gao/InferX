#include <cuda_fp16.h>
#include <nvbench/nvbench.cuh>

#include "inferx/common/math.cuh"
#include "inferx/kernel/TransposeDispatcher.cuh"
#include "inferx/utils/device_vector.h"

template <typename T>
void transpose_bench(nvbench::state& state, nvbench::type_list<T>) {
  const auto m = state.get_int64("M");
  const auto n = state.get_int64("N");

  inferx::utils::device_vector<T> vec_d(m * n);
  inferx::utils::device_vector<T> vec_s(m * n);

  state.collect_cupti_metrics();
  state.add_global_memory_reads<T>(vec_s.size());
  state.add_global_memory_writes<T>(vec_d.size());
  state.exec([&](nvbench::launch& launch) {
    inferx::kernel::TransposeDispatcher()(launch.get_stream(), vec_s.data(),
                                          vec_d.data(), {m, n}, {1, 0});
  });
}
NVBENCH_BENCH_TYPES(transpose_bench,
                    NVBENCH_TYPE_AXES(nvbench::type_list<__half, float>))
    .add_int64_axis("M", {10240})
    .add_int64_axis("N", {1024});
