# topopt: realtime 3D phase-field topology optimization on WebGPU, as a C++ library plus thin frontends.
#
# Use from another project:
#   add_subdirectory(path/to/cpp)            # or FetchContent
#   target_link_libraries(app PRIVATE topopt::topopt <your WebGPU implementation>)
# The library itself only needs the WebGPU headers (<webgpu/webgpu_cpp.h>, as shipped by Dawn and by Emscripten's
# emdawnwebgpu port). Where they come from, in this order:
#   TOPOPT_WEBGPU_TARGET       a target of yours that carries the include path (and, if you like, the implementation)
#   TOPOPT_WEBGPU_INCLUDE_DIR  a directory that contains webgpu/webgpu_cpp.h
#   Emscripten                 the emdawnwebgpu port (TOPOPT_EMDAWNWEBGPU_PORT, default: the one built into Emscripten)
#   an existing Dawn target    dawn::webgpu_dawn / webgpu_dawn (Dawn added by the parent project)
#   find_package(Dawn)         e.g. the prebuilt package that tools/fetch_deps.sh puts into third_party/dawn
# Only the frontends (TOPOPT_BUILD_APPS) and tools link a WebGPU implementation.
cmake_minimum_required(VERSION 3.22)
project(topopt VERSION 0.1.0 LANGUAGES CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(TOPOPT_IS_TOP_LEVEL ON)
else()
  set(TOPOPT_IS_TOP_LEVEL OFF)
endif()

option(TOPOPT_BUILD_APPS "Build the frontends (headless CLI; GLFW window when GLFW is available; web page under Emscripten)" ${TOPOPT_IS_TOP_LEVEL})
option(TOPOPT_BUILD_TOOLS "Build the developer tools (WGSL dump, tests)" ${TOPOPT_IS_TOP_LEVEL})
set(TOPOPT_WEBGPU_TARGET "" CACHE STRING "Target that provides <webgpu/webgpu_cpp.h> to the library (default: found automatically)")
set(TOPOPT_WEBGPU_INCLUDE_DIR "" CACHE PATH "Directory that contains webgpu/webgpu_cpp.h (alternative to TOPOPT_WEBGPU_TARGET)")
set(TOPOPT_EMDAWNWEBGPU_PORT "emdawnwebgpu" CACHE STRING "Emscripten: value of --use-port for WebGPU (a port name or the path of a port file)")
set(TOPOPT_DEPS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party" CACHE PATH "Where tools/fetch_deps.sh put the prebuilt dependencies")

if(TOPOPT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ---------------------------------------------------------------- WebGPU
# topopt_webgpu_headers: what the library compiles against. topopt_webgpu_impl: what the frontends link (may be empty
# when the consumer links the implementation itself).
add_library(topopt_webgpu_headers INTERFACE)
add_library(topopt_webgpu_impl INTERFACE)
set(TOPOPT_HAVE_WEBGPU_IMPL OFF)
if(TOPOPT_WEBGPU_TARGET)
  target_link_libraries(topopt_webgpu_headers INTERFACE ${TOPOPT_WEBGPU_TARGET})
  set(TOPOPT_HAVE_WEBGPU_IMPL ON)  # the consumer's target is expected to bring the implementation
elseif(TOPOPT_WEBGPU_INCLUDE_DIR)
  target_include_directories(topopt_webgpu_headers INTERFACE "${TOPOPT_WEBGPU_INCLUDE_DIR}")
elseif(EMSCRIPTEN)
  target_compile_options(topopt_webgpu_headers INTERFACE "--use-port=${TOPOPT_EMDAWNWEBGPU_PORT}")
  target_link_options(topopt_webgpu_impl INTERFACE "--use-port=${TOPOPT_EMDAWNWEBGPU_PORT}")
  set(TOPOPT_HAVE_WEBGPU_IMPL ON)
else()
  if(NOT TARGET dawn::webgpu_dawn AND NOT TARGET webgpu_dawn)
    find_package(Threads REQUIRED)
    find_package(Dawn CONFIG QUIET HINTS "${TOPOPT_DEPS_DIR}/dawn/lib64/cmake/Dawn" "${TOPOPT_DEPS_DIR}/dawn/lib/cmake/Dawn")
  endif()
  if(TARGET dawn::webgpu_dawn)
    # headers only for the library: the include directory of the package, without the static library
    target_link_libraries(topopt_webgpu_headers INTERFACE dawn::dawn_public_config)
    target_link_libraries(topopt_webgpu_impl INTERFACE dawn::webgpu_dawn)
    set(TOPOPT_HAVE_WEBGPU_IMPL ON)
  elseif(TARGET webgpu_dawn)
    target_include_directories(topopt_webgpu_headers INTERFACE $<TARGET_PROPERTY:webgpu_dawn,INTERFACE_INCLUDE_DIRECTORIES>)
    target_link_libraries(topopt_webgpu_impl INTERFACE webgpu_dawn)
    set(TOPOPT_HAVE_WEBGPU_IMPL ON)
  else()
    message(FATAL_ERROR
      "topopt: no WebGPU headers found. Either run cpp/tools/fetch_deps.sh (prebuilt Dawn into cpp/third_party), "
      "pass -DDawn_DIR=<dawn install>/lib/cmake/Dawn, or set TOPOPT_WEBGPU_TARGET / TOPOPT_WEBGPU_INCLUDE_DIR. See cpp/README.md.")
  endif()
endif()

if(EMSCRIPTEN AND TOPOPT_BUILD_APPS)
  # the web frontend reports errors of the library (C++ exceptions) to the page
  add_compile_options(-fwasm-exceptions)
endif()

# ---------------------------------------------------------------- shaders -> generated source
file(GLOB_RECURSE TOPOPT_WGSL_FILES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.wgsl" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.txt")
set(TOPOPT_WGSL_CPP "${CMAKE_CURRENT_BINARY_DIR}/generated/topopt_wgsl_embedded.cpp")
add_custom_command(
  OUTPUT "${TOPOPT_WGSL_CPP}"
  COMMAND "${CMAKE_COMMAND}" "-DSHADER_DIR=${CMAKE_CURRENT_SOURCE_DIR}/shaders" "-DOUT=${TOPOPT_WGSL_CPP}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_wgsl.cmake"
  DEPENDS ${TOPOPT_WGSL_FILES} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_wgsl.cmake"
  COMMENT "Embedding WGSL shaders"
  VERBATIM)

# ---------------------------------------------------------------- library
add_library(topopt STATIC
  src/renderer.cpp
  src/solver.cpp
  src/spline.cpp
  src/wgsl.cpp
  "${TOPOPT_WGSL_CPP}")
add_library(topopt::topopt ALIAS topopt)
target_include_directories(topopt PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_include_directories(topopt PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_features(topopt PUBLIC cxx_std_20)
target_link_libraries(topopt PUBLIC topopt_webgpu_headers)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  # no fused multiply-add: the host-side setup arithmetic is meant to be reproducible across compilers and targets
  target_compile_options(topopt PRIVATE -ffp-contract=off -Wall -Wextra)
endif()

# ---------------------------------------------------------------- frontends and tools
if((TOPOPT_BUILD_APPS OR TOPOPT_BUILD_TOOLS) AND NOT TOPOPT_HAVE_WEBGPU_IMPL)
  message(WARNING "topopt: frontends and tools need a WebGPU implementation (Dawn); skipping them")
elseif(TOPOPT_BUILD_APPS OR TOPOPT_BUILD_TOOLS)
  add_subdirectory(apps)
endif()
