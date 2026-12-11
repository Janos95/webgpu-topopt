# Web frontend (Emscripten): topopt_web.js + topopt_web.wasm, loaded by 3d.html / page.js in this directory.
#   emcmake cmake -S cpp -B cpp/build/web -DTOPOPT_EMDAWNWEBGPU_PORT=<path>/emdawnwebgpu.port.py   (or the built-in port)
#   cmake --build cpp/build/web        ->  cpp/build/web/site/ holds the complete page
add_executable(topopt_web main.cpp)
target_link_libraries(topopt_web PRIVATE topopt::topopt topopt_webgpu_impl)
target_include_directories(topopt_web PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_compile_options(topopt_web PRIVATE -fwasm-exceptions)
target_link_options(topopt_web PRIVATE
  -fwasm-exceptions
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createTopopt -sENVIRONMENT=web
  -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=2GB -sINITIAL_MEMORY=64MB
  "-sEXPORTED_RUNTIME_METHODS=['UTF8ToString','HEAPU8','HEAPF64']"
  "-sEXPORTED_FUNCTIONS=['_main','_malloc','_free']")
set_target_properties(topopt_web PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/site")
# the page: static files next to the module
foreach(f 3d.html page.js)
  configure_file("${CMAKE_CURRENT_SOURCE_DIR}/${f}" "${CMAKE_BINARY_DIR}/site/${f}" COPYONLY)
endforeach()
