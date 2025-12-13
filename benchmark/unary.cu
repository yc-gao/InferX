#include <cuda_fp16.h>
#include <nvbench/nvbench.cuh>

#include "inferx/common/math.cuh"
#include "inferx/kernel/UnaryDispatcher.cuh"
#include "inferx/utils/device_vector.h"

template <typename T>
void copy_bench(nvbench::state& state, nvbench::type_list<T>) {
  const auto elem_size = state.get_int64("ElemSize");

  inferx::utils::device_vector<T> vec_s(elem_size);
  inferx::utils::device_vector<T> vec_d(elem_size);

  state.collect_cupti_metrics();
  state.add_global_memory_reads<T>(elem_size);
  state.add_global_memory_writes<T>(elem_size);
  state.exec([&](nvbench::launch& launch) {
    cudaMemcpyAsync(vec_d.data(), vec_s.data(), sizeof(T) * elem_size,
                    cudaMemcpyDeviceToDevice, launch.get_stream());
  });
}
NVBENCH_BENCH_TYPES(copy_bench,
                    NVBENCH_TYPE_AXES(nvbench::type_list<__half, float>))
    .add_int64_axis("ElemSize",
                    {(1ul << 10) + 1, (1ul << 20) + 1, (1ul << 30) + 1});

template <typename T>
void relu_bench(nvbench::state& state, nvbench::type_list<T>) {
  const auto elem_size = state.get_int64("ElemSize");

  inferx::utils::device_vector<T> vec_s(elem_size);
  inferx::utils::device_vector<T> vec_d(elem_size);

  state.collect_cupti_metrics();
  state.add_global_memory_reads<T>(elem_size);
  state.add_global_memory_writes<T>(elem_size);
  state.exec([&](nvbench::launch& launch) {
    inferx::kernel::UnaryDispatcher()(launch.get_stream(), inferx::Relu(),
                                      vec_s.data(), vec_d.data(), elem_size);
  });
}
NVBENCH_BENCH_TYPES(relu_bench,
                    NVBENCH_TYPE_AXES(nvbench::type_list<__half, float>))
    .add_int64_axis("ElemSize",
                    {(1ul << 10) + 1, (1ul << 20) + 1, (1ul << 30) + 1});
