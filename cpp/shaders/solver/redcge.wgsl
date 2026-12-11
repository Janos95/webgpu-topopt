// Solver kernel family 'redcge'.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct U { nparts: u32, sPQ: u32, sPR: u32, sCurRZ: u32, sPrevRZ: u32, sPrevOpen: u32, p0: u32, p1: u32 };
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
    S[P.sPQ] = sh[0].x;
    let prevOpen = S[P.sPrevOpen];
    let rzPrev = S[P.sPrevRZ];
    let rzCur = S[P.sCurRZ];
    var hasBeta = false;
    if (prevOpen < 0.5 && rzPrev > 0.0 && rzCur > 0.0) {
      let b = rzCur / rzPrev;
      if (b > 0.0 && b < 4.0) { hasBeta = true; }
    }
    S[P.sPR] = select(rzCur, sh[0].y, hasBeta);
  }
}
