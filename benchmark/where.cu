#include <cuda_fp16.h>
#include <nvbench/nvbench.cuh>

#include "inferx/common/math.cuh"
#include "inferx/kernel/WhereDispatcher.cuh"
#include "inferx/utils/device_vector.h"

template <typename T>
void where_bench(nvbench::state& state, nvbench::type_list<T>) {
  const auto elem_size = state.get_int64("ElemSize");

  inferx::utils::device_vector<bool> vec_x0(elem_size);
  inferx::utils::device_vector<T> vec_x1(elem_size);
  inferx::utils::device_vector<T> vec_x2(elem_size);
  inferx::utils::device_vector<T> vec_y(elem_size);

  state.collect_cupti_metrics();
  state.add_global_memory_reads<bool>(elem_size);
  state.add_global_memory_reads<T>(elem_size);
  state.add_global_memory_reads<T>(elem_size);
  state.add_global_memory_writes<T>(elem_size);
  state.exec([&](nvbench::launch& launch) {
    inferx::kernel::WhereDispatcher()(launch.get_stream(), vec_x0.data(),
                                      vec_x1.data(), vec_x2.data(),
                                      vec_y.data(), elem_size);
  });
}
NVBENCH_BENCH_TYPES(where_bench,
                    NVBENCH_TYPE_AXES(nvbench::type_list<__half, float>))
    .add_int64_axis("ElemSize",
                    {(1ul << 10) + 1, (1ul << 20) + 1, (1ul << 30) + 1});
