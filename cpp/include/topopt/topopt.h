// topopt: realtime 3D phase-field topology optimization on WebGPU (solver + volume renderer).
// The library takes a wgpu::Device from the host and records into the host's command encoders; it has no window,
// no file I/O and no event loop. See cpp/README.md.
#pragma once

#include "topopt/renderer.h"
#include "topopt/solver.h"
#include "topopt/spline.h"
#include "topopt/types.h"
