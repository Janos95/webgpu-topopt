# Windowed frontend. Needs GLFW 3.3+ (a system package, or the one tools/fetch_deps.sh builds into third_party/glfw).
find_package(glfw3 CONFIG QUIET HINTS "${TOPOPT_DEPS_DIR}/glfw/lib/cmake/glfw3")
if(NOT TARGET glfw)
  message(STATUS "topopt: GLFW not found, skipping the windowed frontend (topopt_window)")
  return()
endif()
add_executable(topopt_window main.cpp)
target_link_libraries(topopt_window PRIVATE topopt_native glfw)
