// Host helpers for the native frontends and tools: a WebGPU device on the fastest adapter, blocking waits and
// readbacks, GPU timestamps. Written against webgpu_cpp.h; the blocking parts need a native implementation (Dawn).
#pragma once

#include <webgpu/webgpu_cpp.h>

#include "topopt/topopt.h"

#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace app {

struct GpuOptions {
  wgpu::Instance instance = nullptr;          // use this instance (windowed apps create the surface from it first)
  wgpu::Surface compatibleSurface = nullptr;  // for windowed apps
  bool verbose = false;
  bool quantizedTimestamps = false;  // keep Dawn's 0.1 ms rounding of timestamp queries
};

struct Gpu {
  wgpu::Instance instance;
  wgpu::Adapter adapter;
  wgpu::Device device;
  std::string adapterName, driver;
  bool timestamps = false;  // timestamp-query is enabled on the device

  // blocks until everything submitted so far has finished on the GPU
  void waitIdle() const;
  // blocking readback of a buffer range (the buffer needs CopySrc usage)
  std::vector<uint8_t> read(const wgpu::Buffer& buffer, uint64_t offset, uint64_t size) const;
  template <class T>
  std::vector<T> readAs(const wgpu::Buffer& buffer, uint64_t offset, uint64_t count) const {
    const std::vector<uint8_t> bytes = read(buffer, offset, count * sizeof(T));
    std::vector<T> v(count);
    std::memcpy(v.data(), bytes.data(), bytes.size());
    return v;
  }
  // blocking readback of mip level 0 of a 2D RGBA8/BGRA8 texture (needs CopySrc usage) as tightly packed rows
  std::vector<uint8_t> readTexture(const wgpu::Texture& texture, uint32_t width, uint32_t height) const;
};

// an instance that supports blocking waits (WaitAny with a timeout)
wgpu::Instance createInstance();

// Instance + high-performance adapter + device with the large buffer limits the 3D grids need and, when available,
// timestamp-query and float32-filterable (the same requests as the web page makes). Throws std::runtime_error.
Gpu createGpu(const GpuOptions& options = {});

// GPU time of command ranges: begin()/end() write timestamps through empty compute passes around what the caller
// encodes in between; resolve() adds the copy to a readback buffer; readMs() blocks and returns end - begin.
class GpuTimer {
 public:
  explicit GpuTimer(const Gpu& gpu, uint32_t maxSpans = 1);
  bool available() const { return bool(querySet_); }
  void begin(const wgpu::CommandEncoder& enc, uint32_t span = 0) const;
  void end(const wgpu::CommandEncoder& enc, uint32_t span = 0) const;
  void resolve(const wgpu::CommandEncoder& enc) const;
  std::vector<double> readMs() const;  // one value per span; call after submit
  const wgpu::QuerySet& querySet() const { return querySet_; }
  // what resolve() writes: begin and end of each span in ns (16 bytes per span), for a copy in the same encoder
  const wgpu::Buffer& resolveBuffer() const { return resolve_; }

 private:
  const Gpu& gpu_;
  uint32_t spans_;
  wgpu::QuerySet querySet_;
  wgpu::Buffer resolve_, read_;
};

// blocks until the solver has taken a readback that decides the end of a coarse phase (Solver::pendingDecision): for
// tools whose sessions must be reproducible; call after submitting an update
void settleDecisions(const Gpu& gpu, topopt::Solver& solver);
// blocks until solver.init() has finished
void runUntilReady(const Gpu& gpu, topopt::Solver& solver);
// blocking Solver::requestStats
topopt::Stats readStats(const Gpu& gpu, topopt::Solver& solver);

// 8-bit RGBA PNG (stored, no compression library needed)
void writePng(const std::string& path, uint32_t width, uint32_t height, const uint8_t* rgba);

// FNV-1a, 64 bit: fingerprints of fields and frames for the regression checks (cpp/tests)
uint64_t fnv1a(const void* data, size_t size);

std::vector<uint8_t> readFile(const std::string& path);
void writeFile(const std::string& path, const void* data, size_t size);

}  // namespace app
