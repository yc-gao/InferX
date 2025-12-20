include(FetchContent)
FetchContent_Declare(
    absl
    GIT_REPOSITORY https://github.com/abseil/abseil-cpp.git
    GIT_TAG 20250814.1
    EXCLUDE_FROM_ALL
)
FetchContent_MakeAvailable(absl)

