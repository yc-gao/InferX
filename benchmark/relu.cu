#include <cuda_fp16.h>
#include <nvbench/nvbench.cuh>

#include "inferx/kernel/impl/UnaryDispatcher.cuh"
#include "inferx/kernel/impl/math.cuh"
#include "inferx/utils/device_vector.h"

template <typename T>
void relu_bench(nvbench::state& state, nvbench::type_list<T>) {
  const auto elem_size = state.get_int64("ElemSize");

  inferx::utils::device_vector<T> vec_s(elem_size);
  inferx::utils::device_vector<T> vec_d(elem_size);

  state.collect_cupti_metrics();
  state.add_global_memory_reads<T>(elem_size);
  state.add_global_memory_writes<T>(elem_size);
  state.exec([&](nvbench::launch& launch) {
    inferx::kernel::UnaryDispatcher<inferx::kernel::Relu, T, T>()(
        launch.get_stream(), vec_s.data(), vec_d.data(), elem_size);
  });
}
NVBENCH_BENCH_TYPES(relu_bench,
                    NVBENCH_TYPE_AXES(nvbench::type_list<__half, float>))
    .add_int64_axis("ElemSize", {1ul << 20, 1ul << 30});
