// Solver kernel family 'stctrl'.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct CtrlU { nSlots: u32, gslot: u32, ffslot: u32, gmax: f32 };
@group(0) @binding(0) var<uniform> P: CtrlU;
@group(0) @binding(1) var<storage, read_write> S: array<f32>;
@group(0) @binding(2) var<storage, read> TBL: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> IND: array<vec4u>;
var<workgroup> wRun: u32;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lid: u32) {
  if (lid == 0u) {
    let ok = S[P.gslot] <= P.gmax * S[P.ffslot];
    wRun = select(1u, 0u, ok);
    S[161u] = f32(wRun);
  }
  workgroupBarrier();
  let run = (wRun != 0u);
  for (var i = lid; i < P.nSlots; i += 64u) {
    let e = TBL[i];
    if (e.w == 2u) {
      IND[i] = select(vec4u(0u), vec4u(e.xyz, 0u), run);
    }
  }
}
