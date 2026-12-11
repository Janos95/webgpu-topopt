// WGSL sources of the library. The .wgsl files under cpp/shaders/ are the single source of the shader code; CMake
// embeds them into the library (cmake/embed_wgsl.cmake) and this small preprocessor specializes them at run time.
//
// Directives (one per line, leading whitespace allowed):
//   #include "dir/file.wgsl"            insert another embedded file
//   #include "dir/file.wgsl" NAME=text  ... with NAME defined as the rest of the line while expanding the file
//   #if COND / #elif COND / #else / #endif
// COND: names (true when defined and not "", "0" or "false"), NAME == word, NAME != word, !, &&, ||, parentheses.
// Anywhere in a text line, ${NAME} is replaced by the value of NAME (an error if it is not defined).
#pragma once
#include <map>
#include <string>
#include <string_view>

namespace topopt::wgsl {

class Defines {
 public:
  Defines() = default;
  Defines& set(std::string name, std::string value) { m_[std::move(name)] = std::move(value); return *this; }
  Defines& set(std::string name, const char* value) { m_[std::move(name)] = value; return *this; }
  Defines& set(std::string name, bool value) { m_[std::move(name)] = value ? "1" : "0"; return *this; }
  Defines& set(std::string name, int value) { m_[std::move(name)] = std::to_string(value); return *this; }
  Defines& set(std::string name, unsigned value) { m_[std::move(name)] = std::to_string(value); return *this; }
  // a float literal: shortest decimal that round-trips the double, always with a decimal point ("2.0", "0.3")
  Defines& setFloat(std::string name, double value);
  const std::string* find(std::string_view name) const;

 private:
  std::map<std::string, std::string, std::less<>> m_;
};

// shortest round-trip decimal of a double in fixed notation, with ".0" appended to integers
std::string floatLiteral(double value);

// the raw text of an embedded file ("render/pack.wgsl"); throws std::runtime_error if it does not exist
std::string_view raw(std::string_view path);

// the expanded source of an embedded file
std::string source(std::string_view path, const Defines& defines = {});

}  // namespace topopt::wgsl
