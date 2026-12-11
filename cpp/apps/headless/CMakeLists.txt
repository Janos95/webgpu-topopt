add_executable(topopt_headless main.cpp)
target_link_libraries(topopt_headless PRIVATE topopt_native)

add_executable(topopt_record record.cpp)
target_link_libraries(topopt_record PRIVATE topopt_native)
