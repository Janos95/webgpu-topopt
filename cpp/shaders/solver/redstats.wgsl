// Solver kernel family 'redstats'.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct U {
  nparts: u32, base: u32, rrSlot: u32, gslot: u32,
  ffslot: u32, gmax: f32, sPrevOpen: u32, sPrevRZ: u32,
  sPR: u32, commitScales: u32, p1: u32, p2: u32,
};
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PART: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> S: array<f32>;
var<workgroup> sh: array<vec2f, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  var acc = vec2f(0.0);
  for (var i = lid; i < P.nparts; i += 256u) { acc += PART[i].xy; }
  sh[lid] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { sh[lid] += sh[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) {
    let fv = sh[0].x;
    let vKv = sh[0].y;
    S[P.base] = fv;
    S[P.base + 1u] = fv - vKv;
    S[P.base + 2u] = S[P.rrSlot];
    var gateOpen = false;
    var wasPrevOpen = false;
    if (P.sPrevOpen > 0u) {
      wasPrevOpen = S[P.sPrevOpen] > 0.5;
      let rz = S[P.gslot];
      let ok = rz <= P.gmax * S[P.ffslot];
      let badOrth = (P.sPR > 0u) && (S[P.sPR] <= 0.05 * rz);
      gateOpen = ok;
      S[P.sPrevOpen] = select(0.0, 1.0, ok || badOrth);
      S[P.sPrevRZ] = rz;
    }
    if (P.commitScales != 0u) {
      S[170u] = S[169u];
      if (wasPrevOpen && !gateOpen) {
        S[173u] = S[171u];
        S[174u] = S[172u];
      }
      if (gateOpen) {
        S[168u] = min(S[171u], S[173u]);
        S[169u] = min(S[172u], S[174u]);
      } else {
        S[168u] = S[171u];
        S[169u] = S[172u];
      }
    }
  }
}
