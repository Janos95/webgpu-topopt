// Solver kernel family 'desctrl'.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct CtrlU {
  nSlots: u32, gslot: u32, ffslot: u32, gmax: f32,
  mmInner: u32, mmBase: u32, gateSkip: u32, fuseDobj: u32,
};
@group(0) @binding(0) var<uniform> P: CtrlU;
@group(0) @binding(1) var<storage, read_write> S: array<f32>;
@group(0) @binding(2) var<storage, read> TBL: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> IND: array<vec4u>;
var<workgroup> wMask: u32;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lid: u32) {
  if (lid == 0u) {
    let ok = S[P.gslot] <= P.gmax * S[P.ffslot];
    let dirty = S[160u] > 0.5;
    let runDes = ok || (P.gateSkip == 0u);
    var runDobj = false;
    if (P.fuseDobj != 0u) {
      if (ok) {
        S[160u] = 1.0;
      } else {
        runDobj = dirty && !runDes;
        S[160u] = 0.0;
      }
    }
    if (!ok) {
      for (var t = 0u; t < P.mmInner; t++) {
        S[P.mmBase + 8u * t + 5u] = -1.0;
        S[P.mmBase + 8u * t + 6u] = 0.0;
      }
    }
    var m = 0u;
    if (runDes)  { m |= (1u << 0u); }
    if (runDobj) { m |= (1u << 1u); }
    wMask = m;
  }
  workgroupBarrier();
  let mask = wMask;
  for (var i = lid; i < P.nSlots; i += 64u) {
    let e = TBL[i];
    if (e.w != 2u) {
      let en = ((mask >> e.w) & 1u) != 0u;
      IND[i] = select(vec4u(0u), vec4u(e.xyz, 0u), en);
    }
  }
}
