// Studio look. The same volume and the same opacity model as the classic look (extinction sigma * phi^power per cell;
// gray phi stays semi-transparent haze) lit like a studio shot of a cast or printed part:
//  - key light with a soft shadow and sky light with ambient occlusion, both from cones traced through a
//    transmittance pyramid of the volume (built by small prep passes, see occ0.wgsl). The cones start at one point
//    per pixel, the opacity-weighted mean depth along the ray, and scale the light collected along the ray. Haze
//    shadows and occludes in proportion to its density, like everything else;
//  - GGX specular + diffuse material, a procedural environment (sky gradient, overhead softbox, rim light, floor
//    bounce) for the ambient light and the reflections;
//  - a floor that receives the shadow and contact occlusion and runs into the backdrop without a horizon line;
//  - the opacity is integrated between samples (phi linear along a step), so there is no step banding and the
//    per-pixel jitter (noise) of the classic look is not needed;
//  - shading normals from 4-cell voxel means where the surface is broad (no voxel terraces, see surfAt), and normals
//    on material that is cut by a domain face (the outside counts as empty in the gradient);
//  - AgX tone mapping, a slight vignette, dithering of the 8-bit output, antialiased arrow edges and support hatching.
// Nothing here changes which phi is shown: no thresholding, cleanup or temporal blending.
// STAGE: compute (storage buffer) | fragment (render pass) | storage (compute into a storage texture of format FORMAT).

const PI: f32 = 3.14159265;
const DT: f32 = ${STEP}; // ray step in cells
struct Uni { eye: vec4f, fw: vec4f, rt: vec4f, up: vec4f, light: vec4f, load: vec4f, img: vec4f, load2: vec4f,
  slo: array<vec4f, 6>, shi: array<vec4f, 6>,
  skip: vec4f, // x: primary empty threshold on the brick value, z: brick edge in cells
  alo: vec4f, ahi: vec4f, // bounding box of the load arrows; alo.w > 0.5: arrows are shown
  bd: vec4f,   // brick grid size
  key: vec4f,  // rgb: key light (irradiance / pi), w: tan of its angular radius
  sky: vec4f,  // rgb: zenith radiance, w: range of the ambient occlusion
  hor: vec4f,  // rgb: horizon radiance, w: floor height
  gnd: vec4f,  // rgb: floor albedo, w: radius of the light pool on the floor
  alb: vec4f,  // rgb: albedo, w: roughness
  f0: vec4f,   // rgb: specular reflectance at normal incidence, w: metalness
  post: vec4f, // exposure, vignette, contrast, saturation
  misc: vec4f, // x: brightness of the far floor, y: start offset of the cones (cells), z: range of the floor occlusion, w: rim light
  c0: vec4f,   // rgb: radiance of the unshadowed floor, w: fraction of it that lights the part from below
  nrm: vec4f,  // x: level of NT for the smooth normals
  cblo: vec4f, // xyz: clearance box min, w: enabled
  cbhi: vec4f }; // xyz: clearance box max, w: highlight
@group(0) @binding(0) var<uniform> U: Uni;
@group(0) @binding(1) var T: texture_3d<f32>;
@group(0) @binding(2) var SM: sampler;
@group(0) @binding(4) var<storage, read> BR: array<u32>;
#if USES_OC
@group(0) @binding(5) var OC: texture_3d<f32>;
#endif
#if SMOOTH_NORMALS
@group(0) @binding(6) var NT: texture_3d<f32>;
#endif
// Shading normal (xyz) and how much of a surface the point is (w; haze: 0) from the gradient gr of the display volume.
// The gradient over +-2 cells follows the voxel terraces of a surface that lies at a shallow angle to the grid, and
// its length changes quickly across the interface; the gradient of the 4-cell voxel means (NT) does neither. NT is
// used where it is strong (broad surfaces) and the fine gradient where NT cancels (features of a few cells).
fn surfAt(p: vec3f, gr: vec3f) -> vec4f {
  let gl = length(gr);
  let nf = -gr / max(gl, 1e-6);
  let wf = clamp(gl * U.light.w * 6.0, 0.0, 1.0);
#if SMOOTH_NORMALS
  let c = textureSampleLevel(NT, SM, p / vec3f(U.eye.w, 1.0, U.fw.w), U.nrm.x).rgb;
  let l = length(c);
  let sc = smoothstep(${NORMAL_LO}, ${NORMAL_HI}, l) * smoothstep(0.02, 0.1, wf);
  let m = mix(nf, -c / max(l, 1e-5), sc);
  return vec4f(m / max(length(m), 1e-5), max(wf, sc));
#else
  return vec4f(nf, wf);
#endif
}
fn volAt(p: vec3f) -> vec4f { return textureSampleLevel(T, SM, p / vec3f(U.eye.w, 1.0, U.fw.w), 0.0); }
fn boxHit(o: vec3f, d: vec3f, lo: vec3f, hi: vec3f) -> vec2f {
  let inv = 1.0 / d;
  let a = (lo - o) * inv; let b = (hi - o) * inv;
  let tmin = min(a, b); let tmax = max(a, b);
  return vec2f(max(max(tmin.x, tmin.y), max(tmin.z, 0.0)), min(min(tmax.x, tmax.y), tmax.z));
}
// Clearance box (a prescribed void region): faint fill and a wireframe along its edges, a pixel-footprint wide.
// back: the far faces, drawn behind everything (edges only).
fn shadeClearBox(p: vec3f, t: f32, pixA: f32, back: bool) -> vec4f {
  let df = min(abs(p - U.cblo.xyz), abs(U.cbhi.xyz - p));
  let edgeDist = min(max(df.x, df.y), min(max(df.y, df.z), max(df.z, df.x)));
  let hl = U.cbhi.w;
  let ew = max(0.0045, t * pixA * mix(1.8, 2.5, hl));
  let edge = 1.0 - smoothstep(0.45 * ew, 1.45 * ew, edgeDist);
  let wireCol = mix(vec3f(0.92, 0.34, 0.06), vec3f(1.25, 0.55, 0.12), hl);
  let fillCol = vec3f(0.95, 0.52, 0.22);
  if (back) {
    return vec4f(wireCol, edge * mix(0.38, 0.58, hl));
  }
  let fillA = mix(0.07, 0.14, hl);
  let a = clamp(fillA + edge * (mix(0.86, 0.96, hl) - fillA), 0.0, 1.0);
  let col = mix(fillCol, wireCol, edge);
  return vec4f(col, a);
}
fn brickAt(c: vec3i, bd: vec3i) -> f32 { return f32(BR[u32((c.z * bd.y + c.y) * bd.x + c.x)] & 255u); }
#include "render/sdf.wgsl"

fn hash12(p: vec2u, s: u32) -> f32 {
  var h = (p.x * 0x9E3779B1u) ^ (p.y * 0x85EBCA77u) ^ (s * 0xC2B2AE3Du);
  h ^= h >> 15u; h *= 0x2C1B3C6Du; h ^= h >> 12u; h *= 0x297A2D39u; h ^= h >> 15u;
  return f32(h >> 8u) / 16777216.0;
}
// ---- environment: sky gradient above, the lit floor below (darker right under the part)
fn ambUp() -> vec3f { return 0.5 * (U.sky.rgb + U.hor.rgb); }
fn floorGlow(y: f32) -> vec3f { let q = max(y - U.hor.w, 0.0); return U.c0.rgb * (U.c0.w * q / (q + 0.12)); }
fn envD(d: vec3f, y: f32) -> vec3f { // low-frequency radiance for the ambient gather
  return mix(floorGlow(y), mix(U.hor.rgb, U.sky.rgb, clamp(d.y, 0.0, 1.0)), smoothstep(-0.25, 0.25, d.y));
}
fn envS(r: vec3f, rough: f32, y: f32) -> vec3f { // radiance for reflections, blurred by the roughness
  let s = 0.06 + 0.5 * rough;
  var e = mix(floorGlow(y), mix(U.hor.rgb, U.sky.rgb, clamp(r.y, 0.0, 1.0)), smoothstep(-s, s, r.y));
  e += U.sky.rgb * smoothstep(0.80 - s, 0.90 + 0.3 * s, r.y); // overhead softbox
  e += vec3f(U.misc.w) * smoothstep(0.86 - s, 0.98, dot(r, vec3f(-0.597, 0.398, -0.696))); // rim light behind the part
  return e;
}
// light leaving a surface (or haze, wN -> 0) element before shadow and occlusion: sky part, key part, reflections
struct Lit { amb: vec3f, dir: vec3f, env: vec3f };
fn shade(n: vec3f, wN: f32, v: vec3f, y: f32, alb: vec3f, f0: vec3f, rough: f32, metal: f32) -> Lit {
  let L = U.light.xyz;
  let nl = max(dot(n, L), 0.0); let nv = max(dot(n, v), 0.02);
  let hv = normalize(L + v);
  let nh = max(dot(n, hv), 0.0); let vh = max(dot(v, hv), 0.0);
  let a = clamp(rough * rough + 0.5 * U.key.w, 0.01, 1.0); // the light's size widens the highlight
  let a2 = a * a;
  let dd = nh * nh * (a2 - 1.0) + 1.0;
  let DV = a2 / (PI * dd * dd) * 0.5 / (nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2) + 1e-4); // GGX
  let fr = f0 + (1.0 - f0) * pow(1.0 - vh, 5.0);
  let kd = alb * (1.0 - metal);
  let fg = floorGlow(y); let au = ambUp();
  var o: Lit;
  o.dir = U.key.rgb * (kd * mix(0.5, nl, wN) + (wN * PI * DV * nl) * fr);
  o.amb = kd * mix(0.5 * (fg + au), mix(fg, au, 0.5 + 0.5 * n.y), wN);
  let c = rough * vec4f(-1.0, -0.0275, -0.572, 0.022) + vec4f(1.0, 0.0425, 1.04, -0.04); // split-sum fit (Karis)
  let a004 = min(c.x * c.x, exp2(-9.28 * nv)) * c.x + c.y;
  let ab = vec2f(-1.04, 1.04) * a004 + c.zw;
  o.env = wN * (f0 * ab.x + ab.y) * envS(reflect(-v, n), rough, y);
  return o;
}
#if USES_OC

// Fraction of the light inside a cone (apex p, axis dir, k = 2 tan(half-angle)) that is not blocked by the volume.
// One sample per step; a step is as long as the cone is wide there and reads the pyramid level whose voxels have
// that size, so each sample accounts for one voxel along the axis. The steps are laid out from the far end (where
// the cone leaves the domain, or 'range') towards the apex, and the one step that is cut at the near end (the apex,
// or where the cone enters the domain) reads a voxel of its own length: cutting a coarse step in any cruder way
// shows as ripples in the shadow. Occluders fade out towards 'range'.
fn cone(p: vec3f, dir: vec3f, k: f32, tmin: f32, range: f32) -> f32 {
  let ext = vec3f(U.eye.w, 1.0, U.fw.w); let h = U.light.w;
  let dg = select(dir, vec3f(1e-6), abs(dir) < vec3f(1e-6));
  let bh = boxHit(p, dg, vec3f(0.0), ext);
  let t0 = max(bh.x, tmin);
  var t = min(bh.y, range); // far end of the current step
  let w = dir * dir;
  let g = k / (1.0 + 0.5 * k); // step length / far end, from: length = k * distance of the step's centre
  var tr = 1.0;
  for (var i = 0; i < 48; i++) {
    if (t - t0 < 1e-3 * h) { break; }
    let dm = max(2.0 * h, g * t);
    let st = min(dm, t - t0);
    let vx = max(st, 2.0 * h); // voxel size read by this step
    let tm = t - 0.5 * st;
    var tv = dot(textureSampleLevel(OC, SM, (p + tm * dir) / ext, log2(vx / (2.0 * h))).rgb, w);
    if (st < vx) { tv = pow(tv, st / vx); }
    let f = tm / range;
    tr *= mix(tv, 1.0, f * f);
    if (tr < 0.004) { break; }
    t -= dm;
  }
  return tr;
}
#endif
#if AO

// ambient light at p with normal n relative to the unoccluded value (rgb), and the mean visibility (a)
fn ambient(p: vec3f, n: vec3f) -> vec4f {
  let sg = select(-1.0, 1.0, n.z >= 0.0); // orthonormal basis (Duff et al.)
  let a = -1.0 / (sg + n.z); let b = n.x * n.y * a;
  let t1 = vec3f(1.0 + sg * n.x * n.x * a, sg * b, -sg * n.x); let t2 = vec3f(b, sg + n.y * n.y * a, -n.y);
  var cs = array<vec4f, ${AO}>(${CONES});
  var num = vec3f(0.0); var den = vec3f(0.0); var vis = 0.0;
  for (var i = 0; i < ${AO}; i++) {
    let c = cs[i];
    let dir = c.x * t1 + c.y * t2 + c.z * n;
    let e = c.w * envD(dir, p.y);
    let tr = cone(p, dir, ${CONE_K}, 0.0, U.sky.w);
    num += tr * e; den += e; vis += c.w * tr;
  }
  return vec4f(num / max(den, vec3f(1e-5)), vis);
}
// Sky visibility of a floor point: one cone up and four tilted outwards. Outside of the domain's footprint the cones
// start at the nearest footprint point and the occlusion fades with the distance (a cone that starts next to the
// domain would miss it, which leaves a hard edge along the footprint).
fn floorAO(pg: vec3f) -> f32 {
  let ext = vec3f(U.eye.w, 1.0, U.fw.w);
  let q = clamp(pg.xz, vec2f(0.0), ext.xz);
  let fd = 1.0 - length(pg.xz - q) / (0.5 * U.misc.z);
  if (fd <= 0.0) { return 1.0; }
  let p = vec3f(q.x, pg.y, q.y);
  var v = 0.36 * cone(p, vec3f(0.0, 1.0, 0.0), 1.2, 0.0, U.misc.z);
  v += 0.16 * cone(p, vec3f(0.5657, 0.6, 0.5657), 1.2, 0.0, U.misc.z);
  v += 0.16 * cone(p, vec3f(-0.5657, 0.6, 0.5657), 1.2, 0.0, U.misc.z);
  v += 0.16 * cone(p, vec3f(0.5657, 0.6, -0.5657), 1.2, 0.0, U.misc.z);
  v += 0.16 * cone(p, vec3f(-0.5657, 0.6, -0.5657), 1.2, 0.0, U.misc.z);
  return mix(1.0, v, fd * fd);
}
#endif
fn backdrop(o: vec3f, d: vec3f) -> vec3f {
  let L = U.light.xyz;
#if GROUND
  if (d.y < -1e-5 && o.y > U.hor.w) {
    let pg = o + ((U.hor.w - o.y) / d.y) * d;
    let ext = vec3f(U.eye.w, 1.0, U.fw.w);
    let r = length(pg.xz - 0.5 * ext.xz) / U.gnd.w;
    let pool = mix(U.misc.x, 1.0, 1.0 / (1.0 + r * r * r * r));
    var sh = 1.0; var ao = 1.0;
#if SHADOWS
    sh = cone(pg, L, 2.0 * U.key.w, 0.0, 1e9);
#endif
#if AO
    ao = floorAO(pg);
#endif
    return U.gnd.rgb * (U.key.rgb * (L.y * sh) + ambUp() * ao) * pool;
  }
#endif
  return U.c0.rgb * U.misc.x * (1.0 + 0.10 * smoothstep(0.0, 0.5, d.y));
}
fn tonemap(c: vec3f) -> vec3f {
#if TONE_AGX
  // AgX (Troy Sobotka) in the compact form of Benjamin Wrensch: inset matrix, log2 encoding, sigmoid fit, look, outset
  let m = mat3x3f(0.842479062253094, 0.0423282422610123, 0.0423756549057051, 0.0784335999999992, 0.878468636469772, 0.0784336, 0.0792237451477643, 0.0791661274605434, 0.879142973793104);
  let mi = mat3x3f(1.19687900512017, -0.0528968517574562, -0.0529716355144438, -0.0980208811401368, 1.15190312990417, -0.0980434501171241, -0.0989611768448433, -0.0989611768448433, 1.15107367264116);
  var v = (clamp(log2(max(m * max(c, vec3f(0.0)), vec3f(1e-10))), vec3f(-12.47393), vec3f(4.026069)) + 12.47393) / 16.5;
  let v2 = v * v; let v4 = v2 * v2;
  v = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232;
  v = pow(max(v, vec3f(0.0)), vec3f(U.post.z));
  let l = dot(v, vec3f(0.2126, 0.7152, 0.0722));
  return clamp(mi * (l + U.post.w * (v - l)), vec3f(0.0), vec3f(1.0));
#else
  return pow(clamp(c, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
#endif
}
fn render(pix: vec2u) -> vec3f {
  let W = u32(U.img.x); let H = u32(U.img.y);
  let uv = vec2f((f32(pix.x) + 0.5) / f32(W) * 2.0 - 1.0, 1.0 - (f32(pix.y) + 0.5) / f32(H) * 2.0);
  let o = U.eye.xyz;
  let d = normalize(U.fw.xyz + uv.x * U.rt.w * U.rt.xyz + uv.y * U.up.w * U.up.xyz);
  let L = U.light.xyz;
  let ext = vec3f(U.eye.w, 1.0, U.fw.w);
  let pixA = 2.0 * U.up.w / U.img.y; // angle of one pixel
  // arrows: sphere trace, only for rays that reach the arrows' bounding box
  // (a ray that passes within a pixel of an arrow covers it partly: antialiased edges)
  var tA = 1e9; var aA = 0.0;
  let ab = boxHit(o, d, U.alo.xyz, U.ahi.xyz);
  if (U.alo.w > 0.5 && ab.y >= ab.x) { var t = max(ab.x - 0.01, 0.0); var best = 1e9; var tb = 0.0;
    for (var k = 0; k < 160; k++) {
      let dd = sdArrows(o + t * d);
      if (dd < 0.0005) { tA = t; aA = 1.0; break; }
      if (dd < best * t) { best = dd / t; tb = t; }
      t += dd; if (t > ab.y + 0.05) { break; }
    }
    if (aA == 0.0 && best < pixA) { tA = tb; aA = 1.0 - best / pixA; } }
  // supports (clamped regions)
  var tW = 1e9;
  for (var k = 0; k < i32(U.load2.z); k++) {
    let sh = boxHit(o, d, U.slo[k].xyz, U.shi[k].xyz);
    if (sh.y > sh.x && sh.x < tW) { tW = sh.x; }
  }
  // clearance box (prescribed void envelope)
  var tC0 = 1e9; var tC1 = 1e9;
  if (U.cblo.w > 0.5) {
    let ch = boxHit(o, d, U.cblo.xyz, U.cbhi.xyz);
    if (ch.y > ch.x) { tC0 = ch.x; tC1 = ch.y; }
  }
  let bh = boxHit(o, d, vec3f(0.0), ext);
  let h = U.light.w;
  let dt = DT * h;
  var Tr = 1.0;
  // light collected along the ray, split by what scales it later: sky (occlusion), key (shadow), reflections, unlit
  var cAmb = vec3f(0.0); var cDir = vec3f(0.0); var cEnv = vec3f(0.0); var cFlat = vec3f(0.0);
  var gAcc = vec3f(0.0); var tAcc = 0.0; var wAcc = 0.0; // opacity-weighted gradient and depth
  var wallDone = false; var arrowDone = false; var c0Done = false; var c1Done = false;
#if JITTER
  let t0 = bh.x + fract(52.9829189 * fract(dot(vec2f(pix), vec2f(0.06711056, 0.00583715)))) * dt;
#else
  let t0 = bh.x;
#endif
  let tEnd = select(bh.x, bh.y, bh.y > bh.x);
  var nS = 0;
  if (tEnd > t0) { nS = i32(ceil((tEnd - t0) / dt)); }
  var k = 0; var done = false;
  var kp = -9; var php = 0.0; var fp = 0.0; var gp = vec3f(0.0); // previous sample (for the integral over the step)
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
      #include "render/studio_surf.wgsl" TC=t
      if (Tr < 0.004) { done = true; break; }
      let p = o + t * d;
      let vs = volAt(p);
      let ph = vs.a;
      // optical depth of the step that ends at this sample: sigma * mean of phi^power, with phi linear between
      // the two samples (exact integral); a point sample after skipped bricks
      let f1 = pow(ph, U.img.w + 1.0);
      var m = f1 / max(ph, 1e-6);
      var gc = vs.rgb;
#if PREINT
      if (kp == k - 1) {
        let dp = ph - php;
        if (abs(dp) > 0.004) { m = (f1 - fp) / ((U.img.w + 1.0) * dp); } else { m = 0.5 * (m + fp / max(php, 1e-6)); }
        gc = 0.5 * (gc + gp);
      }
      kp = k; php = ph; fp = f1; gp = vs.rgb;
#endif
      let tau = U.img.z * m * DT;
      if (tau > 1e-4) {
        let a = 1.0 - exp(-tau);
        // gradient of the display volume (stored: 128 + 255 (phi(p + 2h) - phi(p - 2h)) / 2); outward normal = -gradient
        let gr = (gc * 2.0 - vec3f(256.0 / 255.0)) / (4.0 * h);
        let w = Tr * a;
        if (dot(gr, gr) * h * h < 1e-5) { // haze (no gradient): scatters the same in all directions, no reflections
          let kd = U.alb.rgb * (1.0 - U.f0.w);
          cAmb += w * kd * (0.5 * (floorGlow(p.y) + ambUp())); cDir += w * U.key.rgb * (0.5 * kd);
        } else {
          let sf = surfAt(p, gr);
          let lit = shade(sf.xyz, sf.w, -d, p.y, U.alb.rgb, U.f0.rgb, U.alb.w, U.f0.w);
          cAmb += w * lit.amb; cDir += w * lit.dir; cEnv += w * lit.env;
        }
        gAcc += w * gr; tAcc += w * (t - 0.5 * dt); wAcc += w;
        Tr *= 1.0 - a;
        if (Tr < 0.004) { // surfaces before the next lattice sample, then stop
          #include "render/studio_surf.wgsl" TC=select(1e9, t0 + f32(k + 1) * dt, k + 1 < nS)
          done = true; break;
        }
      }
      k++;
    }
  }
  if (!done)
  #include "render/studio_surf.wgsl" TC=1e9
  var col = cFlat;
  if (wAcc > 0.002) {
    // One shading point per pixel for the shadow and the occlusion: the opacity-weighted mean depth. On a surface
    // that is the surface; in haze the middle of what is visible. (The depth where the transmittance crosses 1/2
    // would jump wherever a thin layer in front of something reaches 50% opacity.)
    let ps = o + (tAcc / wAcc) * d;
    let sf = surfAt(ps, gAcc / wAcc);
    let nm = mix(-d, sf.xyz, sf.w); // haze has no normal: face the viewer
    let n = select(-d, nm / max(length(nm), 1e-5), length(nm) > 1e-3);
    let p = ps + n * (U.misc.y * h);
    var sh = 1.0; var am = vec4f(1.0);
#if SHADOWS
    sh = cone(p, L, 2.0 * U.key.w, 0.0, 1e9);
#endif
#if AO
    am = ambient(p, n);
    { // brighter than plain occlusion for light materials: light bounces between the surfaces (Jimenez et al.)
      let al = U.alb.rgb; let x = am.rgb;
      am = vec4f(max(x, ((x * (2.0404 * al - 0.3324) + (-4.7951 * al + 0.6417)) * x + (2.7552 * al + 0.6903)) * x), am.a);
    }
#endif
    // occlusion of the reflections (Lagarde)
    let so = clamp(pow(max(dot(n, -d), 0.0) + am.a, exp2(-16.0 * U.alb.w - 1.0)) - 1.0 + am.a, 0.0, 1.0);
    col += cAmb * am.rgb + cDir * sh + cEnv * so;
  }
  if (Tr > 0.004) { col += Tr * backdrop(o, d); }
  let vg = 1.0 - U.post.y * smoothstep(0.45, 1.3, length(vec2f(uv.x, uv.y * U.img.y / U.img.x)));
  var g = tonemap(col * (U.post.x * vg));
#if DITHER
  g = clamp(g + vec3f((hash12(pix, 1u) + hash12(pix, 2u) - 1.0) / 255.0), vec3f(0.0), vec3f(1.0));
#endif
  return g;
}
#if STAGE == compute

@group(0) @binding(3) var<storage, read_write> OUT: array<u32>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = u32(U.img.x); let H = u32(U.img.y);
  if (gid.x >= W || gid.y >= H) { return; }
  let g = render(gid.xy);
  let u = vec3u(round(g * 255.0));
  OUT[gid.y * W + gid.x] = u.x | (u.y << 8u) | (u.z << 16u) | (255u << 24u);
}
#elif STAGE == fragment

#include "render/fullscreen_vs.wgsl"
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f { return vec4f(render(vec2u(pos.xy)), 1.0); }
#else

@group(0) @binding(3) var OUT: texture_storage_2d<${FORMAT}, write>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = u32(U.img.x); let H = u32(U.img.y);
  if (gid.x >= W || gid.y >= H) { return; }
  let g = render(gid.xy);
  textureStore(OUT, vec2i(gid.xy), vec4f(g, 1.0));
}
#endif
