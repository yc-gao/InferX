#include <cute/tensor.hpp>
#include <nvbench/nvbench.cuh>

#include "inferx/common/cuda.cuh"
#include "inferx/utils/device_vector.h"
#include "inferx/utils/kernel_launcher.cuh"

#define cute_print(x)   \
  cute::print(#x ": "); \
  cute::print(x);       \
  cute::print('\n');

struct NativeGemm {
  template <typename T>
  void operator()(cudaStream_t stream, T const* a_buf, T const* b_buf, T* c_buf,
                  int m, int n, int k) {
    auto a_tensor =
        cute::make_tensor(cute::make_gmem_ptr(a_buf), cute::make_shape(m, k),
                          cute::make_stride(k, cute::Int<1>{}));
    auto b_tensor =
        cute::make_tensor(cute::make_gmem_ptr(b_buf), cute::make_shape(n, k),
                          cute::make_stride(k, cute::Int<1>{}));
    auto c_tensor =
        cute::make_tensor(cute::make_gmem_ptr(c_buf), cute::make_shape(m, n),
                          cute::make_stride(n, cute::Int<1>{}));
    auto cta_tiler =
        cute::make_shape(cute::Int<128>{}, cute::Int<128>{}, cute::Int<8>{});
    auto thread_tiler =
        cute::make_shape(cute::Int<16>{}, cute::Int<16>{}, cute::Int<8>{});
    auto thread_shape = cute::transform(cta_tiler, thread_tiler,
                                        [](auto a, auto b) { return a / b; });

    dim3 dim_grid(cute::ceil_div(m, cute::get<0>(cta_tiler)),
                  cute::ceil_div(n, cute::get<1>(cta_tiler)));
    dim3 dim_block(cute::get<0>(thread_shape), cute::get<1>(thread_shape));
    inferx::utils::kernel_launcher<<<dim_grid, dim_block, 0, stream>>>(
        *this, a_tensor, b_tensor, c_tensor, cta_tiler, thread_tiler);
  }

  template <typename T0, typename T1, typename T2, typename T3, typename T4>
  INFERX_DEVICE void Execute(void*, const T0& a_tensor, const T1& b_tensor,
                             T2& c_tensor, const T3& cta_tiler,
                             const T4& thread_tiler) {
    auto cta_coord = cute::make_coord(blockIdx.x, blockIdx.y, cute::_);
    auto a_tensor_block =
        cute::local_tile(a_tensor, cta_tiler, cta_coord,
                         cute::Step<cute::_1, cute::X, cute::_1>{});
    auto b_tensor_block =
        cute::local_tile(b_tensor, cta_tiler, cta_coord,
                         cute::Step<cute::X, cute::_1, cute::_1>{});
    auto c_tensor_block =
        cute::local_tile(c_tensor, cta_tiler, cta_coord,
                         cute::Step<cute::_1, cute::_1, cute::X>{});

#pragma unroll
    for (int i = 0; i < cute::size<2>(a_tensor_block); ++i) {
      gemm_block(a_tensor_block(cute::_, cute::_, i),
                 b_tensor_block(cute::_, cute::_, i), c_tensor_block,
                 thread_tiler);
    }
  }

  template <typename T0, typename T1, typename T2, typename T3>
  INFERX_DEVICE void gemm_block(T0 a_tensor, T1 b_tensor, T2 c_tensor,
                                T3 thread_tiler) {
    auto thread_coord = cute::make_coord(threadIdx.x, threadIdx.y, cute::_);
    auto a_tensor_thread =
        cute::local_tile(a_tensor, thread_tiler, thread_coord,
                         cute::Step<cute::_1, cute::X, cute::_1>{});
    auto b_tensor_thread =
        cute::local_tile(b_tensor, thread_tiler, thread_coord,
                         cute::Step<cute::X, cute::_1, cute::_1>{});
    auto c_tensor_thread =
        cute::local_tile(c_tensor, thread_tiler, thread_coord,
                         cute::Step<cute::_1, cute::_1, cute::X>{});
    auto c_frag = cute::make_tensor_like(c_tensor_thread);
    cute::clear(c_frag);

#pragma unroll
    for (int i = 0; i < cute::size<2>(a_tensor_thread); ++i) {
      auto a_frag =
          cute::make_tensor_like(a_tensor_thread(cute::_, cute::_, i));
      cute::copy(a_tensor_thread(cute::_, cute::_, i), a_frag);
      auto b_frag =
          cute::make_tensor_like(b_tensor_thread(cute::_, cute::_, i));
      cute::copy(b_tensor_thread(cute::_, cute::_, i), b_frag);

      cute::gemm(a_frag, b_frag, c_frag);
    }
    cute::copy(c_frag, c_tensor_thread);
  }
};

template <typename T>
void gemm_bench(nvbench::state& state, nvbench::type_list<T>) {
  auto m = 5120;
  auto n = 5120;
  auto k = 4096;

  inferx::utils::device_vector<T> a_buf(m * k);
  inferx::utils::device_vector<T> b_buf(k * n);
  inferx::utils::device_vector<T> c_buf(m * n);

  state.collect_cupti_metrics();
  state.add_element_count(m * n * k * 2 + m * n * 2);
  state.add_global_memory_reads<T>(a_buf.size());
  state.add_global_memory_reads<T>(b_buf.size());
  state.add_global_memory_writes<T>(c_buf.size());
  state.exec([&](nvbench::launch& launch) {
    NativeGemm()(launch.get_stream(), a_buf.data(), b_buf.data(), c_buf.data(),
                 m, n, k);
  });
}
NVBENCH_BENCH_TYPES(gemm_bench, NVBENCH_TYPE_AXES(nvbench::type_list<float>));
