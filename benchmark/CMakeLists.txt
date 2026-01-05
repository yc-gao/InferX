macro(add_benchmark name)
    add_executable(${name} ${ARGN})
    target_link_libraries(${name} PRIVATE
        nvbench::nvbench
        nvbench::main
        inferx
    )
endmacro()

add_benchmark(unary unary.cu)
add_benchmark(where where.cu)
add_benchmark(binary binary.cu)
add_benchmark(reduce reduce.cu)
add_benchmark(gemm gemm.cu)
add_benchmark(transpose transpose.cu)
