# Web frontend (Emscripten): topopt_web.js + topopt_web.wasm, the module behind the page (3d.html in the repository
# root loads cpp/web/page.js, which imports it). cpp/tools/build_web.sh builds it and puts it into cpp/web/.
add_executable(topopt_web main.cpp ../common/footbridge.cpp)
target_link_libraries(topopt_web PRIVATE topopt::topopt topopt_webgpu_impl)
target_include_directories(topopt_web PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_compile_options(topopt_web PRIVATE -fwasm-exceptions)
target_link_options(topopt_web PRIVATE
  -fwasm-exceptions
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createTopopt -sENVIRONMENT=web
  -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=2GB -sINITIAL_MEMORY=64MB
  "-sEXPORTED_RUNTIME_METHODS=['UTF8ToString','HEAPU8','HEAPF64']"
  "-sEXPORTED_FUNCTIONS=['_main','_malloc','_free']")
set_target_properties(topopt_web PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/web")
