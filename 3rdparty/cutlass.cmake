include(ExternalProject)

ExternalProject_Add(
    cutlass_download
    GIT_REPOSITORY https://github.com/NVIDIA/cutlass.git
    GIT_TAG v4.2.1
    CONFIGURE_COMMAND ""
    BUILD_COMMAND ""
    INSTALL_COMMAND ""
)

ExternalProject_Get_property(cutlass_download SOURCE_DIR)
add_library(CUTLASS INTERFACE)
target_include_directories(CUTLASS INTERFACE
    "${SOURCE_DIR}/include"
)
add_dependencies(CUTLASS cutlass_download)

