// Small helpers over webgpu_cpp.h shared by the solver and the renderer (internal).
#pragma once

#include <webgpu/webgpu_cpp.h>

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace topopt::gpu {

inline wgpu::Buffer buffer(const wgpu::Device& device, uint64_t size, wgpu::BufferUsage usage, const char* label = nullptr) {
  wgpu::BufferDescriptor d;
  d.size = size;
  d.usage = usage;
  if (label) d.label = label;
  return device.CreateBuffer(&d);
}

inline wgpu::ShaderModule shaderModule(const wgpu::Device& device, const std::string& code, const char* label = nullptr) {
  wgpu::ShaderSourceWGSL src;
  src.code = wgpu::StringView(code.data(), code.size());
  wgpu::ShaderModuleDescriptor d;
  d.nextInChain = &src;
  if (label) d.label = label;
  return device.CreateShaderModule(&d);
}

// compute pipeline with the automatic layout
inline wgpu::ComputePipeline computePipeline(const wgpu::Device& device, const std::string& code, const char* label = nullptr,
                                             const char* entryPoint = "main") {
  wgpu::ComputePipelineDescriptor d;
  d.compute.module = shaderModule(device, code, label);
  d.compute.entryPoint = entryPoint;
  if (label) d.label = label;
  return device.CreateComputePipeline(&d);
}

// one bind group resource
struct Res {
  Res(const wgpu::Buffer& b) { e.buffer = b; }                      // NOLINT(google-explicit-constructor)
  Res(const wgpu::TextureView& v) { e.textureView = v; }            // NOLINT(google-explicit-constructor)
  Res(const wgpu::Sampler& s) { e.sampler = s; }                    // NOLINT(google-explicit-constructor)
  Res(const wgpu::Buffer& b, uint64_t offset, uint64_t size) { e.buffer = b; e.offset = offset; e.size = size; }
  wgpu::BindGroupEntry e;
};

// bind group for group 0 of a pipeline with entries at explicit binding numbers
template <class Pipeline>
wgpu::BindGroup bindGroupAt(const wgpu::Device& device, const Pipeline& pipeline, std::vector<std::pair<uint32_t, Res>> entries,
                            uint32_t group = 0) {
  std::vector<wgpu::BindGroupEntry> e;
  e.reserve(entries.size());
  for (auto& [binding, res] : entries) { res.e.binding = binding; e.push_back(res.e); }
  wgpu::BindGroupDescriptor d;
  d.layout = pipeline.GetBindGroupLayout(group);
  d.entryCount = e.size();
  d.entries = e.data();
  return device.CreateBindGroup(&d);
}

// bind group for group 0 of a pipeline with entries at bindings 0, 1, 2, ...
template <class Pipeline>
wgpu::BindGroup bindGroup(const wgpu::Device& device, const Pipeline& pipeline, std::initializer_list<Res> resources) {
  std::vector<std::pair<uint32_t, Res>> entries;
  uint32_t i = 0;
  for (const Res& r : resources) entries.emplace_back(i++, r);
  return bindGroupAt(device, pipeline, std::move(entries));
}

inline uint32_t ceilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

}  // namespace topopt::gpu
