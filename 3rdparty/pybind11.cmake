if(INFERX_ENABLE_PYTHON)
    include(FetchContent)

    FetchContent_Declare(
        pybind11
        GIT_REPOSITORY https://github.com/pybind/pybind11.git
        GIT_TAG v3.0.1
        EXCLUDE_FROM_ALL
    )
    FetchContent_MakeAvailable(pybind11)
endif()
