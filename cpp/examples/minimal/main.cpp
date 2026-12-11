// The whole API in one file: optimize a cantilever on a 128x64x64 grid for 200 updates and write a picture.
// Everything except the two topopt:: classes is ordinary WebGPU host code (webgpu_cpp.h).
#include <topopt/topopt.h>

#include <cstdio>
#include <fstream>
#include <vector>

int main() {
  // ---- a WebGPU device (any device with the adapter's buffer limits will do)
  static const wgpu::InstanceFeatureName kTimedWait[] = {wgpu::InstanceFeatureName::TimedWaitAny};
  wgpu::InstanceDescriptor instanceDesc;
  instanceDesc.requiredFeatureCount = 1;
  instanceDesc.requiredFeatures = kTimedWait;
  wgpu::Instance instance = wgpu::CreateInstance(&instanceDesc);
  wgpu::Adapter adapter;
  wgpu::RequestAdapterOptions adapterOptions;
  adapterOptions.powerPreference = wgpu::PowerPreference::HighPerformance;
  instance.WaitAny(instance.RequestAdapter(&adapterOptions, wgpu::CallbackMode::WaitAnyOnly,
                                           [&](wgpu::RequestAdapterStatus, wgpu::Adapter a, wgpu::StringView) { adapter = std::move(a); }),
                   UINT64_MAX);
  if (!adapter) { std::fprintf(stderr, "no WebGPU adapter\n"); return 1; }
  wgpu::Limits adapterLimits, limits;
  adapter.GetLimits(&adapterLimits);
  limits.maxBufferSize = adapterLimits.maxBufferSize;  // large grids need large buffers
  limits.maxStorageBufferBindingSize = adapterLimits.maxStorageBufferBindingSize;
  wgpu::DeviceDescriptor deviceDesc;
  deviceDesc.requiredLimits = &limits;
  deviceDesc.SetUncapturedErrorCallback([](const wgpu::Device&, wgpu::ErrorType, wgpu::StringView m) { std::fprintf(stderr, "WebGPU: %.*s\n", int(m.length), m.data); });
  wgpu::Device device;
  instance.WaitAny(adapter.RequestDevice(&deviceDesc, wgpu::CallbackMode::WaitAnyOnly,
                                         [&](wgpu::RequestDeviceStatus, wgpu::Device d, wgpu::StringView) { device = std::move(d); }),
                   UINT64_MAX);
  if (!device) { std::fprintf(stderr, "no WebGPU device\n"); return 1; }
  auto waitForGpu = [&] {
    instance.WaitAny(device.GetQueue().OnSubmittedWorkDone(wgpu::CallbackMode::WaitAnyOnly, [](wgpu::QueueWorkDoneStatus, wgpu::StringView) {}), UINT64_MAX);
    instance.ProcessEvents();
  };

  // ---- the optimizer: a block clamped at x = 0 with a small downward load patch near the far end
  const topopt::Grid grid{128, 64, 64};
  topopt::Solver solver(device, grid, {.gamma = 0.35});
  const topopt::Support wall{{0, 0, 0, 0, 1, 1}};
  const topopt::Load load{.cx = 0.92, .cy = 0.5, .cz = 0.5, .w = 0.06};
  solver.setScene({&wall, 1});
  solver.setLoad(load);
  solver.init();
  while (!solver.ready()) { waitForGpu(); solver.update(); }
  for (int i = 0; i < 200; i++) {
    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    solver.encodeStep(encoder);  // in an interactive app: one or more of these per frame, in the frame's encoder
    wgpu::CommandBuffer commands = encoder.Finish();
    device.GetQueue().Submit(1, &commands);
  }
  solver.requestStats();
  while (solver.statsSerial() == 0) { waitForGpu(); solver.update(); }
  std::printf("objective %.4f, %.1f%% material\n", solver.stats().J, 100 * solver.stats().volFrac);

  // ---- a picture of the design: the renderer reads the solver's phi buffer
  const uint32_t W = 960, H = 540;
  topopt::Renderer renderer(device, grid, solver.phi(), {.width = W, .height = H});
  renderer.setView({.az = 0.75, .el = 0.36, .dist = 3.1, .fov = 32}, load, {&wall, 1});
  wgpu::BufferDescriptor readDesc;
  readDesc.size = uint64_t(W) * H * 4;
  readDesc.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
  wgpu::Buffer pixels = device.CreateBuffer(&readDesc);
  wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
  renderer.encode(encoder);  // into renderer.output(); encodeTo() draws into a texture view such as a window surface
  encoder.CopyBufferToBuffer(renderer.output(), 0, pixels, 0, readDesc.size);
  wgpu::CommandBuffer commands = encoder.Finish();
  device.GetQueue().Submit(1, &commands);
  instance.WaitAny(pixels.MapAsync(wgpu::MapMode::Read, 0, readDesc.size, wgpu::CallbackMode::WaitAnyOnly, [](wgpu::MapAsyncStatus, wgpu::StringView) {}), UINT64_MAX);
  const uint8_t* rgba = static_cast<const uint8_t*>(pixels.GetConstMappedRange(0, readDesc.size));
  std::ofstream ppm("cantilever.ppm", std::ios::binary);
  ppm << "P6\n" << W << " " << H << "\n255\n";
  for (uint64_t i = 0; i < uint64_t(W) * H; i++) ppm.write(reinterpret_cast<const char*>(rgba + 4 * i), 3);
  std::printf("wrote cantilever.ppm\n");
  return 0;
}
