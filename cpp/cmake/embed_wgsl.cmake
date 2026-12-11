# Writes OUT, a C++ source with every .wgsl file under SHADER_DIR as a string (script mode: cmake -DSHADER_DIR=...
# -DOUT=... -P embed_wgsl.cmake). The files are stored as raw string literals in chunks below the 16 kB limit that
# some compilers put on one literal.
file(GLOB_RECURSE files RELATIVE "${SHADER_DIR}" "${SHADER_DIR}/*.wgsl" "${SHADER_DIR}/*.txt")
list(SORT files)
set(body "")
set(table "")
set(n 0)
foreach(f IN LISTS files)
  file(READ "${SHADER_DIR}/${f}" text)
  string(FIND "${text}" ")wgsl\"" bad)
  if(NOT bad EQUAL -1)
    message(FATAL_ERROR "${f} contains the raw-string terminator )wgsl\"")
  endif()
  string(LENGTH "${text}" len)
  string(APPEND body "static const char kFile${n}[] =\n")
  set(pos 0)
  while(pos LESS len)
    string(SUBSTRING "${text}" ${pos} 8000 chunk)
    string(APPEND body "R\"wgsl(${chunk})wgsl\"\n")
    math(EXPR pos "${pos} + 8000")
  endwhile()
  if(len EQUAL 0)
    string(APPEND body "\"\"\n")
  endif()
  string(APPEND body ";\n")
  string(APPEND table "  {\"${f}\", kFile${n}},\n")
  math(EXPR n "${n} + 1")
endforeach()
file(WRITE "${OUT}.tmp" "// Generated from cpp/shaders by cmake/embed_wgsl.cmake. Do not edit.
namespace topopt::wgsl {
struct EmbeddedFile { const char* path; const char* text; };
${body}
extern const EmbeddedFile kEmbeddedFiles[] = {
${table}};
extern const unsigned kEmbeddedFileCount = ${n};
}  // namespace topopt::wgsl
")
execute_process(COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${OUT}.tmp" "${OUT}")
file(REMOVE "${OUT}.tmp")
