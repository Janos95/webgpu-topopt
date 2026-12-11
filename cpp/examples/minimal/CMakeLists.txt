# How another project uses the library: bring your own WebGPU, add the library, link.
#   cmake -S cpp/examples/minimal -B build -DDawn_DIR=<dawn>/lib64/cmake/Dawn && cmake --build build && ./build/minimal
cmake_minimum_required(VERSION 3.22)
project(topopt_minimal LANGUAGES CXX)

# 1. the project's own WebGPU implementation (here: an installed Dawn)
find_package(Threads REQUIRED)
find_package(Dawn CONFIG REQUIRED)

# 2. the library, compiled against that WebGPU (FetchContent works the same way with SOURCE_SUBDIR cpp)
set(TOPOPT_WEBGPU_TARGET dawn::webgpu_dawn)
add_subdirectory(../.. topopt)

add_executable(minimal main.cpp)
target_link_libraries(minimal PRIVATE topopt::topopt)
