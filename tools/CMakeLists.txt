add_executable(inferx-opt
    inferx_opt.cc
)
target_link_libraries(inferx-opt PRIVATE
    inferx
)
