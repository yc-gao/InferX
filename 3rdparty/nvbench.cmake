if(INFERX_ENABLE_BENCHMARK)
    include(FetchContent)
    FetchContent_Declare(
        nvbench
        GIT_REPOSITORY  https://github.com/NVIDIA/nvbench.git
        GIT_TAG         92d2e01cd1ec32ecb914888a8b3374923d818165
        EXCLUDE_FROM_ALL
    )
    FetchContent_MakeAvailable(nvbench)
endif()
