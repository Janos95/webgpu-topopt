// Number formatting and helpers that reproduce the JavaScript solver's shader constants exactly (internal).
#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <string>

namespace topopt::jsnum {

// Number.prototype.toPrecision(p): p significant digits, ties rounded up, exponent form outside 1e-6 <= |x| < 10^p.
// All numeric constants in the solver's WGSL are printed this way with p = 9, which is enough to round-trip an f32.
inline std::string toPrecision(double x, int p = 9) {
  if (!std::isfinite(x)) return x != x ? "NaN" : (x < 0 ? "-Infinity" : "Infinity");
  std::string sign = x < 0 ? "-" : "";
  x = std::fabs(x);
  std::string digits;
  int e = 0;
  if (x == 0) {
    digits.assign(size_t(p), '0');
  } else {
    char buf[900];
    std::snprintf(buf, sizeof buf, "%.800e", x);  // the exact decimal expansion (a double has at most 767 digits)
    std::string s(buf);
    const size_t epos = s.find('e');
    e = std::atoi(s.c_str() + epos + 1);
    std::string all;
    for (size_t i = 0; i < epos; i++) if (s[i] != '.') all += s[i];
    digits = all.substr(0, size_t(p));
    if (all[size_t(p)] >= '5') {  // round half up on the exact expansion
      int i = p - 1;
      while (i >= 0 && digits[size_t(i)] == '9') digits[size_t(i--)] = '0';
      if (i >= 0) digits[size_t(i)]++;
      else { digits = "1" + digits.substr(0, size_t(p - 1)); e++; }
    }
  }
  if (e < -6 || e >= p) {
    std::string m = digits.substr(0, 1);
    if (p > 1) m += "." + digits.substr(1);
    return sign + m + "e" + (e < 0 ? "-" : "+") + std::to_string(std::abs(e));
  }
  if (e == p - 1) return sign + digits;
  if (e >= 0) return sign + digits.substr(0, size_t(e + 1)) + "." + digits.substr(size_t(e + 1));
  return sign + "0." + std::string(size_t(-(e + 1)), '0') + digits;
}

// largest power of two <= x (1 for x <= 0 or non-finite x)
inline double pow2Floor(double x) {
  if (!(x > 0) || !std::isfinite(x)) return 1.0;
  int ex = 0;
  std::frexp(x, &ex);  // x = m * 2^ex, 0.5 <= m < 1
  return std::ldexp(1.0, ex - 1);
}

// Math.hypot as V8 computes it: scaled by the largest magnitude, Kahan summation of the squares
inline double hypot(std::initializer_list<double> values) {
  double m = 0;
  for (double v : values) m = std::fmax(m, std::fabs(v));
  if (m == 0) return 0;
  double sum = 0, comp = 0;
  for (double v : values) {
    const double n = std::fabs(v) / m;
    const double summand = n * n - comp;
    const double prelim = sum + summand;
    comp = (prelim - sum) - summand;
    sum = prelim;
  }
  return std::sqrt(sum) * m;
}

// Math.round: nearest integer, ties towards +infinity
inline double round(double x) { return std::floor(x + 0.5); }

}  // namespace topopt::jsnum
