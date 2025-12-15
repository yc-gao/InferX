cmake_minimum_required(VERSION 3.17)
project(inferx
    VERSION 0.0.1
    LANGUAGES C CXX CUDA)

set(INFERX_ENABLE_BENCHMARK ON CACHE BOOL "Enable benchmark")
set(INFERX_ENABLE_PYTHON ON CACHE BOOL "Enable python")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

set(CMAKE_POSITION_INDEPENDENT_CODE True)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "-pipe -Wall -Wextra")
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

set(CMAKE_CUDA_ARCHITECTURES "80;90" CACHE STRING "The SM architectures to build code for.")
set(CMAKE_CUDA_FLAGS "--extended-lambda --expt-relaxed-constexpr")

set(proj_COMMON_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR};${CMAKE_CURRENT_BINARY_DIR}")

find_package(CUDAToolkit REQUIRED)
find_package(Protobuf REQUIRED)
find_package(Boost REQUIRED CONFIG)

add_subdirectory(3rdparty)

file(GLOB_RECURSE INFERX_SRCS
    inferx/*.cc
    inferx/*.cu
    inferx/*.proto
)
add_library(inferx SHARED
    ${INFERX_SRCS}
)
target_include_directories(inferx PUBLIC
    ${proj_COMMON_INCLUDE_DIRS}
)
target_link_libraries(inferx PUBLIC
    CUDA::cudart CUDA::cuda_driver
    protobuf::libprotobuf
    Boost::boost
    absl::str_format
    GSL
    nvidia::cutlass::cutlass
)
protobuf_generate(TARGET inferx)

add_subdirectory(tools)

if(INFERX_ENABLE_BENCHMARK)
    add_subdirectory(benchmark)
endif()

if(INFERX_ENABLE_PYTHON)
    file(GLOB_RECURSE PYTHON_SRCS
        python/*.cc
        python/*.cu
    )
    pybind11_add_module(py_inferx ${PYTHON_SRCS})
    set_target_properties(py_inferx PROPERTIES
        # BUILD_RPATH "$ORIGIN"
        BUILD_RPATH_USE_ORIGIN ON
    )
    target_link_libraries(py_inferx PUBLIC pybind11::headers inferx)
endif()
