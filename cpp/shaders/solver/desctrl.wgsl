// Solver kernel family 'desctrl'.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct CtrlU {
  nSlots: u32, gslot: u32, ffslot: u32, gmax: f32,
  mmInner: u32, mmBase: u32, gateSkip: u32, fuseDobj: u32,
  rebuildRatio: f32, pqSlot: u32, sPrevOpen: u32, p0: u32,
};
@group(0) @binding(0) var<uniform> P: CtrlU;
@group(0) @binding(1) var<storage, read_write> S: array<f32>;
@group(0) @binding(2) var<storage, read> TBL: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> IND: array<vec4u>;
#if SPARSE
@group(0) @binding(4) var<storage, read_write> COUNTS: array<u32>;
#endif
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
#if SPARSE
    // the line search and the step: on the whole grid (group 7) or on the active tiles (group 8, S[210] says which)
    if (runDes) { m |= select(1u << 7u, 1u << 8u, S[210u] > 0.5); }
    // the rebuild of the active set after the design step (group 9): S[211] says whether it is wanted
    var rebuild = runDes && S[211u] > 0.5;
    // (rebuildRatio > 0) Also when the search direction of this update's sparse state step was far stiffer than its
    // residual says, p.Kp > rebuildRatio * r.z: then the design has moved close to the edge of the active set, where
    // the nodes are held, and the multigrid correction (which knows nothing of that edge) overshoots there. This
    // rebuild does not wait for a design step; the direction then starts afresh (its values on new tiles are old).
    // S[216] counts these rebuilds.
    if (P.rebuildRatio > 0.0 && S[210u] > 0.5 && S[212u] < 0.5 && S[P.pqSlot] > P.rebuildRatio * S[P.gslot]) {
      rebuild = true;
      S[216u] += 1.0;
      if (!runDes) { S[P.sPrevOpen] = 1.0; }
    }
    if (rebuild) { m |= 1u << 9u; }
    // the coarse levels follow the new design at the start of the next update that takes a state step (spmode)
    if (runDes) { COUNTS[8] = 1u; }
#endif
    wMask = m;
  }
  workgroupBarrier();
  let mask = wMask;
  for (var i = lid; i < P.nSlots; i += 64u) {
    let e = TBL[i];
#if !SPARSE
    if ((e.w & 255u) < 2u) {
      let en = ((mask >> e.w) & 1u) != 0u;
      IND[i * 16u] = select(vec4u(0u), vec4u(e.xyz, 0u), en);
    }
#else
    let grp = e.w & 255u;
    if (grp < 2u || (grp >= 7u && grp <= 9u)) {
      let en = ((mask >> grp) & 1u) != 0u;
      let slot = e.w >> 8u;
      var sz = e.xyz;
      if (slot != 0u) { sz = vec3u(COUNTS[slot - 1u], 1u, 1u); }
      IND[i * 16u] = select(vec4u(0u), vec4u(sz, 0u), en);
    }
#endif
  }
}
