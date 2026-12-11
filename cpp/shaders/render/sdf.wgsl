// load arrows: a grid of downward arrows over the load patch
fn sdCyl(p: vec3f, r: f32, h0: f32, h1: f32) -> f32 {
  let d = vec2f(length(p.xz) - r, max(h0 - p.y, p.y - h1));
  return min(max(d.x, d.y), 0.0) + length(max(d, vec2f(0.0)));
}
fn sdCone(p: vec3f, r: f32, h: f32) -> f32 { // tip at origin pointing down, base at y = h
  let q = vec2f(length(p.xz), p.y);
  let k = vec2f(r, h);
  let t = clamp(dot(q, k) / dot(k, k), 0.0, 1.0);
  let c = q - k * t;
  let side = length(c) * select(1.0, -1.0, q.x * h < q.y * r && q.y < h);
  return max(side, max(-q.y, q.y - h));
}
fn sdArrows(p: vec3f) -> f32 {
  let c = U.load.xyz; let hw = max(U.load.w, 0.02); let hz = max(U.load2.x, 0.02); let nz = i32(U.load2.y);
  var d = 1e9;
  let nx = i32(U.load2.w);
  for (var i = 0; i < nx; i++) { for (var j = 0; j < nz; j++) {
    let xo = -hw + 2.0 * hw * f32(i) / f32(max(nx - 1, 1));
    let zo = -hz + 2.0 * hz * f32(j) / f32(max(nz - 1, 1));
    let q = p - (c + vec3f(xo, 0.0, zo));
    // both parts lie within radius 0.022 of the arrow axis, so their distance is >= length(q.xz) - 0.022:
    // an arrow failing this test cannot lower the minimum
    if (length(q.xz) - 0.0221 < d) { d = min(d, min(sdCone(q, 0.022, 0.05), sdCyl(q, 0.008, 0.045, 0.2))); }
  } }
  return d;
}
fn arrowNormal(p: vec3f) -> vec3f {
  let e = 0.001;
  return normalize(vec3f(sdArrows(p + vec3f(e, 0.0, 0.0)) - sdArrows(p - vec3f(e, 0.0, 0.0)),
                         sdArrows(p + vec3f(0.0, e, 0.0)) - sdArrows(p - vec3f(0.0, e, 0.0)),
                         sdArrows(p + vec3f(0.0, 0.0, e)) - sdArrows(p - vec3f(0.0, 0.0, e))));
}
