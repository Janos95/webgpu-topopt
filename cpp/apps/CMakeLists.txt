# Frontends and developer tools. Everything here is host code: device creation, windows, files.
if(EMSCRIPTEN)
  if(TOPOPT_BUILD_APPS)
    add_subdirectory(web)
  endif()
  return()
endif()

# native host helpers (Dawn device, blocking readback, PNG, GPU timing)
add_library(topopt_native STATIC common/native.cpp common/png.cpp common/footbridge.cpp common/overlay.cpp)
target_include_directories(topopt_native PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(topopt_native PUBLIC topopt::topopt topopt_webgpu_impl)

if(TOPOPT_BUILD_TOOLS)
  add_executable(topopt_wgsl_dump ../tools/wgsl_dump.cpp)
  target_link_libraries(topopt_wgsl_dump PRIVATE topopt_native)
  target_include_directories(topopt_wgsl_dump PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src")

  add_executable(topopt_render_check ../tools/render_check.cpp)
  target_link_libraries(topopt_render_check PRIVATE topopt_native)

  add_executable(topopt_solver_check ../tools/solver_check.cpp)
  target_link_libraries(topopt_solver_check PRIVATE topopt_native)

  add_executable(topopt_footbridge_dump ../tools/footbridge_dump.cpp)
  target_link_libraries(topopt_footbridge_dump PRIVATE topopt_native)

  add_executable(topopt_solver_profile ../tools/solver_profile.cpp)
  target_link_libraries(topopt_solver_profile PRIVATE topopt_native)

  add_executable(topopt_solver_trace ../tools/solver_trace.cpp)
  target_link_libraries(topopt_solver_trace PRIVATE topopt_native)
endif()

if(TOPOPT_BUILD_APPS)
  add_subdirectory(headless)
  add_subdirectory(glfw)
endif()
