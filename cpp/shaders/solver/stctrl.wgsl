// Solver kernel family 'stctrl'.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
// Decides after a state step whether the update takes another one (dispatch group P.group): when the gate is closed.
// P.later: the step that follows is the update's third or fourth (SolverParams::gateOnMove); S[161] then keeps what
// the test after the first step said.
struct CtrlU { nSlots: u32, gslot: u32, ffslot: u32, gmax: f32, group: u32, later: u32, p0: u32, p1: u32 };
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
    if (P.later == 0u) { S[161u] = f32(wRun); }
  }
  workgroupBarrier();
  let run = (wRun != 0u);
#if SPARSE
  // a sparse update takes one state step; when it leaves the gate closed, the next update is a dense one
  let sparse = S[200u] > 0.5;
#endif
  for (var i = lid; i < P.nSlots; i += 64u) {
    let e = TBL[i];
    if ((e.w & 255u) == P.group) {
#if SPARSE
      IND[i * 16u] = select(vec4u(0u), vec4u(e.xyz, 0u), run && !sparse);
#else
      IND[i * 16u] = select(vec4u(0u), vec4u(e.xyz, 0u), run);
#endif
    }
  }
}
