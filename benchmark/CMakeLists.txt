macro(add_benchmark name)
    add_executable(${name} ${ARGN})
    target_link_libraries(${name} PRIVATE
        nvbench::nvbench
        nvbench::main
        inferx
    )
endmacro()

add_benchmark(relu relu.cu)
add_benchmark(add add.cu)
add_benchmark(gemm gemm.cu)
