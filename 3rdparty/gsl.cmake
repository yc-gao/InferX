include(FetchContent)

FetchContent_Declare(
    gsl
    GIT_REPOSITORY https://github.com/microsoft/GSL.git
    GIT_TAG v4.2.0
    EXCLUDE_FROM_ALL
)
FetchContent_MakeAvailable(gsl)

