file(GLOB_RECURSE INFERX_PROTOS
    *.proto
)
protobuf_generate(
    OUT_VAR PROTO_SRCS
    PROTOS ${INFERX_PROTOS}
)

file(GLOB_RECURSE INFERX_SRCS
    *.cc
    *.cu
)
add_library(inferx SHARED
    ${PROTO_SRCS}
    ${INFERX_SRCS}
)
target_include_directories(inferx PUBLIC
    ${CMAKE_CURRENT_BINARY_DIR}
    ${proj_COMMON_INCLUDE_DIRS}
)
target_link_libraries(inferx PUBLIC
    CUDA::cudart CUDA::cuda_driver
    protobuf::libprotobuf
    Boost::boost
    fmt::fmt-header-only
    GSL
    nvidia::cutlass::cutlass
)

