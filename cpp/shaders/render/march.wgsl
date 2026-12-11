// Classic look: ray march of the rgba8 display volume (rgb = gradient code, a = phi) with the flat shading of the
// first renderer. STAGE: compute (storage buffer) | fragment (render pass) | storage (compute into a storage texture
// of format FORMAT).

const NE: f32 = 2.0;
struct Uni { eye: vec4f, fw: vec4f, rt: vec4f, up: vec4f, light: vec4f, load: vec4f, img: vec4f, load2: vec4f,
  slo: array<vec4f, 6>, shi: array<vec4f, 6>,
  skip: vec4f, // x: primary empty threshold on the brick value, y: shadow threshold, z: brick edge in cells
  alo: vec4f, ahi: vec4f, // bounding box of the load arrows; alo.w > 0.5: arrows are shown
  bd: vec4f }; // brick grid size
@group(0) @binding(0) var<uniform> U: Uni;
@group(0) @binding(1) var T: texture_3d<f32>;
@group(0) @binding(2) var SM: sampler;
@group(0) @binding(4) var<storage, read> BR: array<u32>;
fn volAt(p: vec3f) -> vec4f { return textureSampleLevel(T, SM, p / vec3f(U.eye.w, 1.0, U.fw.w), 0.0); }
fn phiAt(p: vec3f) -> f32 { return volAt(p).a; }
fn sigma(phi: f32) -> f32 { return U.img.z * pow(clamp(phi, 0.0, 1.0), U.img.w) / U.light.w; } // per unit length
fn boxHit(o: vec3f, d: vec3f, lo: vec3f, hi: vec3f) -> vec2f {
  let inv = 1.0 / d;
  let a = (lo - o) * inv; let b = (hi - o) * inv;
  let tmin = min(a, b); let tmax = max(a, b);
  return vec2f(max(max(tmin.x, tmin.y), max(tmin.z, 0.0)), min(min(tmax.x, tmax.y), tmax.z));
}
fn brickAt(c: vec3i, bd: vec3i) -> f32 { return f32(BR[u32((c.z * bd.y + c.y) * bd.x + c.x)] & 255u); }
#include "render/sdf.wgsl"

// samples t = 2h + 1.5h * k (k < 400); bricks at or below the shadow threshold are stepped over
fn shadow(p: vec3f) -> f32 {
  let L = U.light.xyz;
  let bh = boxHit(p, L, vec3f(0.0), vec3f(U.eye.w, 1.0, U.fw.w));
  let h = U.light.w;
  let ds = 1.5 * h; let t0 = 2.0 * h;
  var tau = 0.0;
  if (bh.y < t0) { return 1.0; }
  let nS = i32(min(400.0, floor((bh.y - t0) / ds) + 1.0));
  let bs = U.skip.z * h;
  let bd = vec3i(U.bd.xyz);
  let dg = select(L, vec3f(1e-12), abs(L) < vec3f(1e-12));
  let inv = 1.0 / dg;
  let stp = vec3i(sign(dg));
  let tDel = abs(bs * inv);
  var cell = clamp(vec3i(floor(p / bs)), vec3i(0), bd - vec3i(1));
  var tM = ((vec3f(cell) + max(sign(dg), vec3f(0.0))) * bs - p) * inv;
  var k = 0;
  // one loop for brick steps and samples (kE: first lattice sample beyond the current brick)
  var kE = i32(min(f32(nS), ceil((min(tM.x, min(tM.y, tM.z)) - t0) / ds)));
  if (kE > 0 && !(brickAt(cell, bd) > U.skip.y)) { k = kE; }
  for (var it = 0; it < 100000; it++) {
    if (k >= kE) {
      if (k >= nS) { break; }
      #include "render/dda_advance.wgsl"
      kE = i32(min(f32(nS), ceil((min(tM.x, min(tM.y, tM.z)) - t0) / ds)));
      if (kE > k && !(brickAt(cell, bd) > U.skip.y)) { k = kE; }
      continue;
    }
    tau += sigma(phiAt(p + (t0 + f32(k) * ds) * L)) * 1.5 * h;
    if (tau > 6.0) { break; }
    k++;
  }
  return exp(-tau);
}
fn render(pix: vec2u) -> vec3f {
  let W = u32(U.img.x); let H = u32(U.img.y);
  let uv = vec2f((f32(pix.x) + 0.5) / f32(W) * 2.0 - 1.0, 1.0 - (f32(pix.y) + 0.5) / f32(H) * 2.0);
  let o = U.eye.xyz;
  let d = normalize(U.fw.xyz + uv.x * U.rt.w * U.rt.xyz + uv.y * U.up.w * U.up.xyz);
  let L = U.light.xyz;
  let ext = vec3f(U.eye.w, 1.0, U.fw.w);
  // background: soft vertical gradient (linear space)
  let bg = mix(vec3f(0.80, 0.81, 0.83), vec3f(0.97, 0.97, 0.96), clamp(uv.y * 0.5 + 0.6, 0.0, 1.0));
  // arrows: sphere trace, only for rays that reach the arrows' bounding box
  var tA = 1e9;
  let ab = boxHit(o, d, U.alo.xyz, U.ahi.xyz);
  if (U.alo.w > 0.5 && ab.y >= ab.x) { var t = 0.0;
    for (var k = 0; k < 160; k++) { let dd = sdArrows(o + t * d); if (dd < 0.0005) { tA = t; break; } t += dd; if (t > 50.0) { break; } } }
  // supports (clamped regions), drawn as hatched violet slabs
  var tW = 1e9;
  for (var k = 0; k < i32(U.load2.z); k++) {
    let sh = boxHit(o, d, U.slo[k].xyz, U.shi[k].xyz);
    if (sh.y > sh.x && sh.x < tW) { tW = sh.x; }
  }
  let bh = boxHit(o, d, vec3f(0.0), ext);
  let h = U.light.w;
  let dt = 0.3 * h;
  var Tr = 1.0;
  var amb = vec3f(0.0); var dif = vec3f(0.0); // split so the shadow can scale the direct part
  var pS = vec3f(-1.0); var haveS = false;
  let albedo = vec3f(0.62, 0.64, 0.68);
  var wallDone = false; var arrowDone = false;
  // per-pixel jitter of the first sample turns step aliasing (wood-grain bands) into fine noise
  let hs = fract(sin(dot(vec2f(pix), vec2f(12.9898, 78.233))) * 43758.5453);
  // volume samples at t0 + k * dt, k < nS
  let t0 = bh.x + hs * dt;
  let tEnd = select(bh.x, bh.y, bh.y > bh.x);
  var nS = 0;
  if (tEnd > t0) { nS = i32(ceil((tEnd - t0) / dt)); }
  var k = 0; var done = false;
  if (nS > 0) {
    let bs = U.skip.z * h;
    let bd = vec3i(U.bd.xyz);
    let dg = select(d, vec3f(1e-12), abs(d) < vec3f(1e-12));
    let inv = 1.0 / dg;
    let stp = vec3i(sign(dg));
    let tDel = abs(bs * inv);
    var cell = clamp(vec3i(floor((o + bh.x * d) / bs)), vec3i(0), bd - vec3i(1));
    var tM = ((vec3f(cell) + max(sign(dg), vec3f(0.0))) * bs - o) * inv;
    // one loop for brick steps and samples (kE: first lattice sample beyond the current brick)
    var kE = i32(min(f32(nS), ceil((min(tM.x, min(tM.y, tM.z)) - t0) / dt)));
    if (kE > 0 && !(brickAt(cell, bd) > U.skip.x)) { k = kE; }
    for (var it = 0; it < 100000; it++) {
      if (k >= kE) {
        if (k >= nS) { break; }
        #include "render/dda_advance.wgsl"
        kE = i32(min(f32(nS), ceil((min(tM.x, min(tM.y, tM.z)) - t0) / dt)));
        if (kE > k && !(brickAt(cell, bd) > U.skip.x)) { k = kE; } // empty brick: step over its samples
        continue;
      }
      let t = t0 + f32(k) * dt;
      #include "render/march_surf.wgsl" TC=t
      if (Tr < 0.004) { done = true; break; }
      let p = o + t * d;
      let vs = volAt(p);
      let sg = sigma(vs.a);
      if (sg * dt > 1e-4) {
        let a = 1.0 - exp(-sg * dt);
        // gradient normal (outward = towards lower phi)
        let e = NE * h;
        var dl = vs.rgb * 2.0 - vec3f(256.0 / 255.0); // stored: 128 + 255 (phi(p + e) - phi(p - e)) / 2
              // Within half a cell of a domain face the texture coordinate is clamped, while the tap pointing
              // inwards should keep moving with p: take that axis from two samples (first samples of rays that
              // enter straight into material, e.g. the loaded top face).
              let lo = p < vec3f(0.5 * h); let hi = p > ext - vec3f(0.5 * h);
              if (lo.x || hi.x) { dl.x = phiAt(p + vec3f(e, 0.0, 0.0)) - phiAt(p - vec3f(e, 0.0, 0.0)); }
              if (lo.y || hi.y) { dl.y = phiAt(p + vec3f(0.0, e, 0.0)) - phiAt(p - vec3f(0.0, e, 0.0)); }
              if (lo.z || hi.z) { dl.z = phiAt(p + vec3f(0.0, 0.0, e)) - phiAt(p - vec3f(0.0, 0.0, e)); }
              let gr = dl / (2.0 * e);
        let gl = length(gr);
        let wN = clamp(gl * h * 6.0, 0.0, 1.0); // how much a surface this sample is
        let n = -gr / max(gl, 1e-6);
        let lam = mix(0.6, max(dot(n, L), 0.0), wN);
        let spec = wN * 0.18 * pow(max(dot(reflect(-L, n), -d), 0.0), 20.0);
        let sky = mix(0.55, 0.5 + 0.5 * n.y, wN);
        amb += Tr * a * albedo * (0.38 * sky);
        dif += Tr * a * (albedo * 0.85 * lam + vec3f(spec));
        Tr *= 1.0 - a;
        if (!haveS && Tr < 0.5) { haveS = true; pS = p; }
        if (Tr < 0.004) { // surfaces before the next lattice sample, then stop
          #include "render/march_surf.wgsl" TC=select(1e9, t0 + f32(k + 1) * dt, k + 1 < nS)
          done = true; break;
        }
      }
      k++;
    }
  }
  if (!done)
  #include "render/march_surf.wgsl" TC=1e9
  var sh = 1.0;
  if (haveS) { sh = 0.25 + 0.75 * shadow(pS); }
  return amb + sh * dif + Tr * bg;
}
#if STAGE == compute

@group(0) @binding(3) var<storage, read_write> OUT: array<u32>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = u32(U.img.x); let H = u32(U.img.y);
  if (gid.x >= W || gid.y >= H) { return; }
  let g = pow(clamp(render(gid.xy), vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
  let u = vec3u(round(g * 255.0));
  OUT[gid.y * W + gid.x] = u.x | (u.y << 8u) | (u.z << 16u) | (255u << 24u);
}
#elif STAGE == fragment

#include "render/fullscreen_vs.wgsl"
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  return vec4f(pow(clamp(render(vec2u(pos.xy)), vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)), 1.0);
}
#else

@group(0) @binding(3) var OUT: texture_storage_2d<${FORMAT}, write>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = u32(U.img.x); let H = u32(U.img.y);
  if (gid.x >= W || gid.y >= H) { return; }
  let g = pow(clamp(render(gid.xy), vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
  textureStore(OUT, vec2i(gid.xy), vec4f(g, 1.0));
}
#endif
