// Solver kernel family 'vec'. Flags: KIND (axpy | copy | xpby).
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct U { n: u32, c: f32, ia: i32, ib: i32, id: i32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, read> X: array<f32>;

fn coef() -> f32 {
  var num = 1.0; if (P.ia >= 0) { num = S[P.ia]; }
  if (P.ib >= 0) { num -= S[P.ib]; }
  var den = 1.0; if (P.id >= 0) { den = S[P.id]; }
  if (!(den > 0.0) && P.id >= 0) { return 0.0; } // guard: CG curvature / quasi-Newton denominators must be positive
  let k = P.c * num / den;
  if (!(abs(k) < 3.0e38)) { return 0.0; }
  return k;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = g.x + g.y * nw.x * 256u;
  if (i >= P.n) { return; }
  let k = coef();
#if KIND == axpy
  if (k != 0.0) { Y[i] += k * X[i]; }
#endif
#if KIND == copy
  _ = k;
  Y[i] = X[i];
#endif
#if KIND == xpby
  Y[i] = X[i] + k * Y[i];
#endif
}
