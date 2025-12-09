#include <cutlass/gemm/device/gemm.h>
#include <nvbench/nvbench.cuh>

#include "inferx/utils/device_vector.h"

template <typename T>
void gemm_bench(nvbench::state& state, nvbench::type_list<T>) {
  const int mat_size = state.get_int64("MatSize");

  inferx::utils::device_vector<T> workspace(mat_size * mat_size);

  inferx::utils::device_vector<T> mat_a(mat_size * mat_size);
  inferx::utils::device_vector<T> mat_b(mat_size * mat_size);
  inferx::utils::device_vector<T> mat_c(mat_size * mat_size);

  float alpha = 1;
  float beta = 0;

  state.collect_cupti_metrics();
  state.add_global_memory_reads<T>(mat_a.size() + mat_b.size());
  state.add_global_memory_writes<T>(mat_c.size());
  state.exec([&](nvbench::launch& launch) {
    using ColumnMajor = cutlass::layout::ColumnMajor;
    using CutlassGemm =
        cutlass::gemm::device::Gemm<T,             // Data-type of A matrix
                                    ColumnMajor,   // Layout of A matrix
                                    T,             // Data-type of B matrix
                                    ColumnMajor,   // Layout of B matrix
                                    T,             // Data-type of C matrix
                                    ColumnMajor>;  // Layout of C
                                                   // matrix
    CutlassGemm gemm_operator;
    typename CutlassGemm::Arguments args(
        {mat_size, mat_size, mat_size},  // Gemm Problem dimensions
        {mat_a.data(), mat_size},        // Tensor-ref for source matrix A
        {mat_b.data(), mat_size},        // Tensor-ref for source matrix B
        {mat_c.data(), mat_size},        // Tensor-ref for source matrix C
        {mat_c.data(), mat_size},  // Tensor-ref for destination matrix D (may
                                   // be different memory than source C matrix)
        {alpha, beta});            // Scalars used in the Epilogue
    gemm_operator(args, nullptr, launch.get_stream());
  });
}
NVBENCH_BENCH_TYPES(gemm_bench,
                    NVBENCH_TYPE_AXES(nvbench::type_list<__half, float>))
    .add_int64_axis("MatSize", {128, 256, 1024, 2048, 4096, 8192});
