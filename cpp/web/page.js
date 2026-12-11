// Interactive 3D demo, page side: controls, status text, camera, the load gizmo and the footbridge's handles (drawn on
// a 2D overlay canvas).
// The optimizer, the renderer and the frame scheduler are the C++ library in topopt_web.wasm (cpp/apps/web/main.cpp,
// built by cpp/tools/build_web.sh); every frame shows the optimizer's current iterate.
import createTopopt from './topopt_web.js';

const qs = new URLSearchParams(location.search);
const $ = id => document.getElementById(id);

// grid: ?n=<nely> gives a 2n x n x n grid (default 512x256x256, ~2.7 GiB of GPU memory).
const NY = [32, 64, 128, 192, 256].includes(+qs.get('n')) ? +qs.get('n') : 256, NX = 2 * NY, NZ = NY;
const resSel = $('res');
resSel.value = String(NY);
resSel.addEventListener('change', () => { const q = new URLSearchParams(location.search); q.set('n', resSel.value); location.search = q.toString(); });

// ?k= fixes the updates per frame (fractional values allowed), ?budget= sets the GPU time per frame the scheduler aims
// for (ms), ?maxpix= caps the internal resolution, ?look=classic selects the flat shading,
// ?readback=1 draws through a 2D canvas (headless browsers without a GPU swap chain), ?orbit=1 orbits until the first drag
const MANUAL_K = qs.has('k') ? Math.max(0.1, Math.min(16, +qs.get('k') || 1)) : -1;
const TARGET_MS = +(qs.get('budget') || 14), MAXPIX = +(qs.get('maxpix') || 1.0e6);
const READBACK = qs.get('readback') === '1';

const msg = $('msg'), canvas = $('gpu'), overlay = $('overlay'), stage = $('stage');
let M = null, SCENES = [], sceneIndex = 0, statusPtr = 0;
let running = true, busy = true, failed = false, started = false;
let W = 0, H = 0, ctx2d = null, startT = 0;
const cam = { az: 0.75, el: 0.36, dist: 3.1, fov: 32, target: null };
let autoOrbit = qs.get('orbit') === '1', lastT = performance.now();
// load (standard scenes) or footbridge state (spline control points, clearance box, load glyph; owned by the module)
let load = null, fb = null, fbHl = false;
const sceneSel = $('scene');

function fail(text) { failed = true; busy = true; msg.textContent = text; msg.style.display = 'grid'; }
const pushCamera = () => M && M._tp_set_camera(cam.az, cam.el, cam.dist, cam.fov, cam.target ? 1 : 0, ...(cam.target || [0, 0, 0]));
const refreshFB = () => { fb = JSON.parse(M.UTF8ToString(M._tp_fb_json())); };

async function init() {
  if (!navigator.gpu) return fail('This demo needs WebGPU (Chrome, Edge or Safari 26+ on a desktop GPU).');
  M = await createTopopt();
  SCENES = JSON.parse(M.UTF8ToString(M._tp_scenes_json()));
  sceneSel.replaceChildren(...SCENES.map(s => new Option(s.name, s.key)));
  sceneIndex = Math.max(0, SCENES.findIndex(s => s.key === qs.get('scene')));
  sceneSel.value = SCENES[sceneIndex].key;
  statusPtr = M._malloc(17 * 8);
  if (READBACK) ctx2d = canvas.getContext('2d');
  M.tpPixels = (px, w, h) => { if (ctx2d && w === canvas.width && h === canvas.height) ctx2d.putImageData(new ImageData(new Uint8ClampedArray(px), w, h), 0, 0); };
  M.tpEvent = (kind, text) => {
    if (kind === 'message') { msg.textContent = text; msg.style.display = 'grid'; }
    else if (kind === 'error') fail(text);
    else if (kind === 'lost') fail('GPU device lost: ' + text + (NY >= 192 ? ' Try a smaller grid from the Grid selector.' : ''));
    else if (kind === 'gpuerror') {
      console.error('GPU error:', text);
      if (busy && !failed) fail(`Could not allocate the ${NX}×${NY}×${NZ} grid on this GPU. Try a smaller grid from the Grid selector.`);
    } else if (kind === 'device') { // the solver exists: size the renderer, set up the first scene
      resize();
      new ResizeObserver(() => { clearTimeout(resize.t); resize.t = setTimeout(resize, 150); }).observe(stage);
      startScene(sceneIndex);
      if (!started) { started = true; requestAnimationFrame(loop); setInterval(() => { M._tp_request_stats(); showStatus(); }, 500); }
    } else if (kind === 'ready') {
      if (failed) return;
      msg.style.display = 'none'; busy = false; startT = performance.now();
      $('toggle').disabled = false; $('restart').disabled = false;
      showStatus();
    }
  };
  // ?sparse=0: every update on the whole grid; ?coarse=N: at most the first N updates at half the resolution (0: none);
  // ?move=N: at most N updates at half the resolution after a move of the load or the regions (0: none);
  // ?gate=G: the relative energy error of the state below which the design moves (default 1e-2)
  M._tp_set_options(qs.get('sparse') === '0' ? 0 : 1, qs.has('coarse') ? Math.max(0, +qs.get('coarse') || 0) : -1, Math.max(0, +qs.get('gate') || 0),
    qs.has('move') ? Math.max(0, +qs.get('move') || 0) : -1);
  // While the half-resolution grid runs, its design is shown interpolated linearly to the display grid.
  // ?coarseview=blocks: every coarse cell as its 2x2x2 cells instead (the same iterate either way)
  if (qs.has('coarseview')) M._tp_set_coarse_view(qs.get('coarseview') === 'blocks' ? 0 : 1);
  // ?adapt=T: a coarse phase ends when the objective changes by less than T (relative) over 20 updates, twice in a
  // row (default 5e-4); ?adapt=0: the coarse phases last ?coarse= / ?move= updates
  if (qs.has('adapt')) M._tp_set_adapt(Math.max(0, +qs.get('adapt') || 0));
  M._tp_init(NY, sceneIndex, READBACK ? 1 : 0, qs.get('look') === 'classic' ? 1 : 0, TARGET_MS, MAXPIX, MANUAL_K);
}

function startScene(i) {
  busy = true;
  sceneIndex = i;
  const sc = SCENES[i];
  drag = null; hover = null;
  load = sc.footbridge ? null : { ...sc.load };
  if (load && load.wz < 0) delete load.wz;
  Object.assign(cam, sc.cam, { target: sc.cam.target ? [...sc.cam.target] : null });
  M._tp_start_scene(i);
  pushCamera();
  fb = null;
  if (sc.footbridge) refreshFB();
}

function resize() {
  const r = stage.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
  let w = Math.max(64, Math.round(r.width * dpr)), h = Math.max(36, Math.round(r.height * dpr));
  // the ray marcher's cost scales with pixels (and is highest while the early design is still gray), so the internal
  // resolution is capped at ~1 megapixel (?maxpix=) and the canvas is upscaled; on a 2x display this keeps rendering
  // at a quarter of the cost
  const s = Math.min(1, Math.sqrt(MAXPIX / (w * h))); w = Math.round(w * s); h = Math.round(h * s);
  overlay.width = Math.round(r.width * dpr); overlay.height = Math.round(r.height * dpr);
  if (w === W && h === H) return;
  W = w; H = h;
  canvas.width = W; canvas.height = H;
  M._tp_resize(W, H);
}

function loop(t) {
  requestAnimationFrame(loop);
  const dtw = Math.min(0.1, (t - lastT) / 1000); lastT = t;
  if (autoOrbit) { cam.az += 0.12 * dtw; pushCamera(); }
  drawGizmo();
  const hl = !!(fb && (drag?.fbBox || hover === 'fb-box'));
  if (hl !== fbHl) { fbHl = hl; M._tp_fb_highlight(hl ? 1 : 0); }
  if (!failed) M._tp_frame(t);
}

function readStatus() {
  M._tp_status(statusPtr);
  const v = M.HEAPF64.subarray(statusPtr >> 3, (statusPtr >> 3) + 17);
  return { fps: v[0], updRate: v[1], rafRate: v[2], budget: v[3], kf: v[4], cEst: v[5] < 0 ? null : v[5], rEst: v[6] < 0 ? null : v[6], updates: v[7],
    stats: v[10] > 0 ? { J: v[8], volFrac: v[9], C: v[14], res: v[15] } : null, loadPad: v[13], encoded: v[12], coarse: v[16] > 0.5 };
}
function showStatus() {
  if (!M || failed) return;
  const s = readStatus();
  const parts = [running ? `${s.fps.toFixed(0)} frames/s · ${s.updRate.toFixed(0)} updates/s` : 'paused', `update ${s.updates}`];
  if (s.stats && isFinite(s.stats.volFrac) && !busy) parts.push(`${(100 * s.stats.volFrac).toFixed(1)}% material`);
  if (s.coarse && !busy) parts.push('half-resolution grid');
  $('status').textContent = parts.join(' · ');
  // for automated tests
  window.__demo = { impl: 'cpp', loadPad: s.loadPad, load, footbridge: !!fb, fps: s.fps, rafRate: s.rafRate, budget: s.budget, kf: s.kf, cEst: s.cEst, rEst: s.rEst,
    updRate: s.updRate, updates: s.updates, encoded: s.encoded, stats: busy ? null : s.stats, coarse: s.coarse, sceneKey: SCENES[sceneIndex].key, NX, NY, NZ, busy, elapsed: (performance.now() - startT) / 1000 };
}

// ---- camera basis (as the renderer's setView) and projection to CSS pixels of the stage
const Lx = NX / NY, Lz = NZ / NY;
const sub = (a, b) => a.map((v, i) => v - b[i]), add = (a, b) => a.map((v, i) => v + b[i]), mul = (a, s) => a.map(v => v * s);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], nrm = a => mul(a, 1 / Math.hypot(...a));
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
function camBasis() {
  const tgt = cam.target || [Lx / 2, 0.45, Lz / 2], c = Math.cos(cam.el);
  const eye = [tgt[0] + cam.dist * c * Math.sin(cam.az), tgt[1] + cam.dist * Math.sin(cam.el), tgt[2] + cam.dist * c * Math.cos(cam.az)];
  const fw = nrm(sub(tgt, eye)), rt = nrm(cross(fw, [0, 1, 0])), up = cross(rt, fw);
  const r = stage.getBoundingClientRect();
  return { eye, fw, rt, up, t: Math.tan(cam.fov * Math.PI / 360), W: r.width, H: r.height };
}
function project(B, p) {
  const q = sub(p, B.eye), z = dot(q, B.fw);
  if (z < 1e-3) return null;
  return [(dot(q, B.rt) / (z * B.t * B.W / B.H) + 1) / 2 * B.W, (1 - dot(q, B.up) / (z * B.t)) / 2 * B.H, z];
}
const rayDir = (B, x, y) => add(B.fw, add(mul(B.rt, (x / B.W * 2 - 1) * B.t * B.W / B.H), mul(B.up, (1 - y / B.H * 2) * B.t)));
const loadPoint = () => [load.cx * Lx, load.cy, load.cz * Lz];

// ---- load gizmo (standard scenes) and the footbridge's spline and clearance-box handles
// load gizmo: three axis arrows (drag along x, y, z) and a center handle (drag in the view plane)
const AXES = [{ axis: 'x', d: [1, 0, 0], color: '#d0453c' }, { axis: 'y', d: [0, 1, 0], color: '#3a9a4a' }, { axis: 'z', d: [0, 0, 1], color: '#2a78d6' }];
const GZ = { len: 78, head: 12, center: 8 };
let drag = null, hover = null, gizmoUsed = false;
function gizmoGeom() {
  if (!load || fb) return null;
  const B = camBasis(), p = loadPoint(), c = project(B, p);
  if (!c) return null;
  const axes = AXES.map(a => {
    const q = project(B, add(p, mul(a.d, 0.05)));
    if (!q) return { ...a, vis: 0 };
    const v = [(q[0] - c[0]) / 0.05, (q[1] - c[1]) / 0.05], L = Math.hypot(...v); // pixels per domain unit along the axis
    const vis = Math.min(1, L / 120); // axes pointing at the viewer fade out
    return { ...a, v, L, u: [v[0] / L, v[1] / L], vis, tip: [c[0] + v[0] / L * GZ.len, c[1] + v[1] / L * GZ.len] };
  });
  return { B, p, c, axes };
}
function hitGizmo(x, y) {
  const G = gizmoGeom();
  if (!G) return null;
  if (Math.hypot(x - G.c[0], y - G.c[1]) <= GZ.center + 4) return { axis: 'free', G };
  let best = null, bd = 9;
  for (const a of G.axes) {
    if (a.vis < 0.3) continue;
    const dx = a.tip[0] - G.c[0], dy = a.tip[1] - G.c[1], tt = Math.max(0, Math.min(1, ((x - G.c[0]) * dx + (y - G.c[1]) * dy) / (dx * dx + dy * dy)));
    const dd = Math.hypot(x - G.c[0] - tt * dx, y - G.c[1] - tt * dy);
    if (dd < bd && tt > 0.15) { bd = dd; best = { axis: a.axis, a, G }; }
  }
  return best;
}
function footbridgeGeom() {
  if (!fb) return null;
  const B = camBasis();
  const samples2d = fb.samples.map(p => project(B, p));
  const anchors = [0, fb.points.length - 1].map(i => ({ index: i, screen: project(B, fb.points[i]) }));
  const handles = [];
  for (let i = 1; i < fb.points.length - 1; i++) {
    const s = project(B, fb.points[i]);
    if (s) handles.push({ index: i, p: fb.points[i], screen: s });
  }
  const boxCenter = fb.clearBox && fb.clearBox.enabled !== false ? [fb.clearBox.cx, fb.clearBox.cy, fb.clearBox.cz] : null;
  const boxScreen = boxCenter ? project(B, boxCenter) : null;
  return { B, samples2d, anchors, handles, boxCenter, boxScreen };
}
function hitFootbridge(x, y) {
  const F = footbridgeGeom();
  if (!F) return null;
  const hits = [];
  for (const h of F.handles) {
    const d = Math.hypot(x - h.screen[0], y - h.screen[1]);
    if (d <= 15) hits.push({ kind: 'handle', index: h.index, p: [...h.p], z: h.screen[2], d });
  }
  if (F.boxScreen) {
    const d = Math.hypot(x - F.boxScreen[0], y - F.boxScreen[1]);
    if (d <= 16) hits.push({ kind: 'box', p: [...F.boxCenter], z: F.boxScreen[2], d });
  }
  if (!hits.length) return null;
  hits.sort((a, b) => a.z - b.z || a.d - b.d);
  return hits[0];
}
function drawSphereHandle(g, cx, cy, r, { fill = '#ffffff', rim = '#1d1d1f', accent = '#2a78d6', active = false, hoverOn = false } = {}) {
  const R = r + (active ? 2 : hoverOn ? 1.2 : 0);
  if (active || hoverOn) {
    g.beginPath(); g.arc(cx, cy, R + (active ? 6 : 4), 0, 2 * Math.PI);
    g.strokeStyle = accent; g.globalAlpha = active ? 0.55 : 0.35; g.lineWidth = 2.5; g.stroke();
    g.globalAlpha = 1;
  }
  g.save();
  g.shadowColor = 'rgba(0,0,0,0.22)'; g.shadowBlur = 5; g.shadowOffsetX = 1; g.shadowOffsetY = 2;
  g.beginPath(); g.arc(cx, cy, R, 0, 2 * Math.PI);
  const grad = g.createRadialGradient(cx - R * 0.3, cy - R * 0.35, R * 0.15, cx, cy, R);
  grad.addColorStop(0, active ? '#ffffff' : fill);
  grad.addColorStop(1, active ? accent : '#e5e7ec');
  g.fillStyle = grad; g.fill();
  g.restore();
  g.beginPath(); g.arc(cx, cy, R, 0, 2 * Math.PI);
  g.lineWidth = 2; g.strokeStyle = active ? '#ffffff' : rim; g.stroke();
}
// distributed load: a row of thin arrows pointing down onto the deck
function drawDistributedLoad2D(g, B, lg) {
  if (!lg || !lg.arrows?.length) return;
  const items = [];
  for (const ar of lg.arrows) {
    const tip = project(B, ar.tip), tail = project(B, ar.tail);
    if (tip && tail) items.push({ tip, tail, a: ar.alpha ?? 1.0 });
  }
  items.sort((u, v) => v.tip[2] - u.tip[2]);
  const arrowLenW = Math.max(lg.arrowLen || 0.12, 1e-4);
  const headLenW = Math.min(0.032, 0.30 * arrowLenW);
  g.lineWidth = 1.35; g.lineCap = 'butt';
  for (const { tip, tail, a } of items) {
    const dx = tip[0] - tail[0], dy = tip[1] - tail[1], lenPx = Math.hypot(dx, dy);
    if (lenPx < 2) continue;
    const ux = dx / lenPx, uy = dy / lenPx, px = -uy, py = ux;
    const headPx = Math.max(4.5, Math.min(lenPx * 0.45, (headLenW / arrowLenW) * lenPx));
    const halfW = headPx * 0.36;
    const bx = tip[0] - ux * headPx, by = tip[1] - uy * headPx;
    const startOff = Math.min(0.9, lenPx * 0.15);
    g.strokeStyle = `rgba(192,92,86,${(0.66 * a).toFixed(3)})`;
    g.beginPath(); g.moveTo(tail[0] + ux * startOff, tail[1] + uy * startOff); g.lineTo(bx + ux * 0.4, by + uy * 0.4); g.stroke();
    g.fillStyle = `rgba(192,92,86,${(0.84 * a).toFixed(3)})`;
    g.beginPath(); g.moveTo(tip[0], tip[1]); g.lineTo(bx + px * halfW, by + py * halfW); g.lineTo(bx - px * halfW, by - py * halfW); g.closePath(); g.fill();
  }
}
function drawFootbridgeUI(g) {
  const F = footbridgeGeom();
  if (!F) return;
  drawDistributedLoad2D(g, F.B, fb.loadGlyph);
  const pts2 = F.samples2d.filter(Boolean);
  if (pts2.length > 1) {
    g.lineCap = 'round'; g.lineJoin = 'round';
    const trace = () => { g.beginPath(); g.moveTo(pts2[0][0], pts2[0][1]); for (let i = 1; i < pts2.length; i++) g.lineTo(pts2[i][0], pts2[i][1]); };
    g.strokeStyle = 'rgba(255,255,255,0.72)'; g.lineWidth = 4.6; trace(); g.stroke();
    g.strokeStyle = 'rgba(26,98,198,0.9)'; g.lineWidth = 2.2; trace(); g.stroke();
  }
  for (const a of F.anchors) {
    if (!a.screen) continue;
    g.beginPath(); g.arc(a.screen[0], a.screen[1], 4, 0, 2 * Math.PI);
    g.fillStyle = 'rgba(235,236,240,0.9)'; g.fill();
    g.lineWidth = 1.5; g.strokeStyle = '#5f626c'; g.stroke();
  }
  const sorted = [...F.handles].sort((a, b) => b.screen[2] - a.screen[2]);
  for (const h of sorted) {
    const active = drag?.fbHandle === h.index;
    const hoverOn = !drag && hover === `fb-${h.index}`;
    drawSphereHandle(g, h.screen[0], h.screen[1], 8, { active, hoverOn });
  }
  if (F.boxScreen) {
    const active = !!drag?.fbBox;
    const hoverOn = !drag && hover === 'fb-box';
    drawSphereHandle(g, F.boxScreen[0], F.boxScreen[1], 8, { fill: '#fff4eb', rim: '#c34c10', accent: '#e66016', active, hoverOn });
  }
  if (!gizmoUsed && F.handles.length) { // first-visit hint, above the middle load arrow
    const midH = F.handles[Math.floor(F.handles.length / 2)];
    const lgA = fb.loadGlyph?.arrows;
    const topRef = lgA?.length ? project(F.B, lgA[Math.floor(lgA.length / 2)].tail) : null;
    const x = (topRef || midH.screen)[0], y = (topRef ? topRef[1] - 28 : midH.screen[1] - 42);
    const text = 'Drag handles to curve deck or move clearance box';
    g.font = '600 13px system-ui, sans-serif'; const tw = g.measureText(text).width;
    g.fillStyle = '#1d1d1f'; g.beginPath(); g.roundRect(x - tw / 2 - 10, y - 13, tw + 20, 26, 6); g.fill();
    g.fillStyle = '#ffffff'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(text, x, y);
  }
}
function drawGizmo() {
  const dpr = overlay.width / Math.max(1, stage.getBoundingClientRect().width), g = overlay.getContext('2d');
  g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, overlay.width, overlay.height);
  if (busy) return;
  if (fb) {
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawFootbridgeUI(g);
    return;
  }
  const G = gizmoGeom();
  if (!G) return;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  const active = drag?.axis ?? hover;
  g.lineCap = 'round';
  for (const a of [...G.axes].sort((p, q) => p.vis - q.vis)) {
    if (a.vis <= 0.05) continue;
    const on = active === a.axis;
    g.globalAlpha = a.vis; g.strokeStyle = g.fillStyle = a.color; g.lineWidth = on ? 4 : 2.5;
    const [ux, uy] = a.u, base = [a.tip[0] - ux * GZ.head, a.tip[1] - uy * GZ.head];
    const w = on ? 7.5 : 6, shaft = () => { g.beginPath(); g.moveTo(G.c[0] + ux * (GZ.center + 2), G.c[1] + uy * (GZ.center + 2)); g.lineTo(base[0], base[1]); };
    const head = () => { g.beginPath(); g.moveTo(a.tip[0], a.tip[1]); g.lineTo(base[0] - uy * w, base[1] + ux * w); g.lineTo(base[0] + uy * w, base[1] - ux * w); g.closePath(); };
    // white outline first so the handles stay readable over the red load arrows and the gray structure
    g.strokeStyle = 'rgba(255,255,255,0.9)'; g.lineWidth = (on ? 4 : 3) + 3; shaft(); g.stroke(); g.lineJoin = 'round'; head(); g.stroke();
    g.strokeStyle = g.fillStyle = a.color; g.lineWidth = on ? 4 : 3; shaft(); g.stroke(); head(); g.fill();
    g.font = '600 11px system-ui, sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillText(a.axis, a.tip[0] + ux * 10, a.tip[1] + uy * 10);
  }
  g.globalAlpha = 1;
  g.beginPath(); g.arc(G.c[0], G.c[1], GZ.center + (active === 'free' ? 2 : 0), 0, 2 * Math.PI);
  g.fillStyle = active === 'free' ? '#ffffff' : 'rgba(255,255,255,0.92)'; g.fill();
  g.lineWidth = 2; g.strokeStyle = '#1d1d1f'; g.stroke();
  if (!gizmoUsed) { // first-visit hint
    const text = 'Drag to move the load', x = G.c[0], y = G.c[1] + GZ.center + 26;
    g.font = '600 13px system-ui, sans-serif'; const tw = g.measureText(text).width;
    g.fillStyle = '#1d1d1f'; g.beginPath(); g.roundRect(x - tw / 2 - 10, y - 13, tw + 20, 26, 6); g.fill();
    g.fillStyle = '#ffffff'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(text, x, y);
  }
}
function moveLoadTo(p) {
  load.cx = Math.min(1, Math.max(0.03, p[0] / Lx));
  load.cy = Math.min(1, Math.max(0.02, p[1]));
  load.cz = Math.min(1, Math.max(0, p[2] / Lz));
  M._tp_set_load(load.cx, load.cy, load.cz);
}
const localXY = e => { const r = overlay.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };

// ---- pointer: handles move the load / spline / clearance box, anything else orbits; wheel zooms
overlay.addEventListener('pointerdown', e => {
  autoOrbit = false;
  overlay.setPointerCapture(e.pointerId);
  const [x, y] = localXY(e);
  if (!busy && fb) {
    const h = hitFootbridge(x, y);
    if (h) {
      gizmoUsed = true;
      drag = h.kind === 'handle' ? { fbHandle: h.index, p0: h.p, m0: [x, y] } : { fbBox: true, p0: h.p, m0: [x, y] };
      return;
    }
  }
  const h = (busy || fb) ? null : hitGizmo(x, y);
  if (h) {
    gizmoUsed = true;
    drag = { axis: h.axis, p0: h.G.p, m0: [x, y], v: h.a?.v, d: h.a?.d };
  } else { drag = { orbit: true, last: [e.clientX, e.clientY] }; overlay.classList.add('dragging'); }
});
overlay.addEventListener('pointermove', e => {
  const [x, y] = localXY(e);
  if (!overlay.hasPointerCapture(e.pointerId) || !drag) {
    if (!busy && fb) {
      const h = hitFootbridge(x, y);
      hover = h ? (h.kind === 'box' ? 'fb-box' : `fb-${h.index}`) : null;
      overlay.style.cursor = hover ? 'move' : '';
      return;
    }
    const h = busy ? null : hitGizmo(x, y);
    hover = h?.axis ?? null;
    overlay.style.cursor = hover ? (hover === 'free' ? 'move' : 'pointer') : '';
    return;
  }
  if (drag.orbit) {
    const [x0, y0] = drag.last; drag.last = [e.clientX, e.clientY];
    const s = 3.2 / stage.getBoundingClientRect().width;
    cam.az -= (e.clientX - x0) * s; cam.el = Math.min(1.45, Math.max(-0.3, cam.el + (e.clientY - y0) * s));
    pushCamera();
  } else if (drag.fbHandle !== undefined) { // in the plane through the start point, facing the camera; limits as below
    const B = camBasis(), dir = rayDir(B, x, y), tt = dot(sub(drag.p0, B.eye), B.fw) / dot(dir, B.fw);
    const p = add(B.eye, mul(dir, tt));
    M._tp_fb_set_point(drag.fbHandle, Math.min(Lx - 0.16, Math.max(0.16, p[0])), Math.min(0.98, Math.max(0.24, p[1])), Math.min(Lz - 0.16, Math.max(0.16, p[2])));
    refreshFB();
  } else if (drag.fbBox) {
    const B = camBasis(), dir = rayDir(B, x, y), tt = dot(sub(drag.p0, B.eye), B.fw) / dot(dir, B.fw);
    const p = add(B.eye, mul(dir, tt));
    M._tp_fb_set_box(Math.min(Lx - 0.25, Math.max(0.25, p[0])), Math.min(0.75, Math.max(fb.clearBox.sy / 2, p[1])), Math.min(Lz + 0.75, Math.max(-0.55, p[2])));
    refreshFB();
  } else if (drag.axis === 'free') { // stay in the plane through the start point, facing the camera
    const B = camBasis(), dir = rayDir(B, x, y), tt = dot(sub(drag.p0, B.eye), B.fw) / dot(dir, B.fw);
    moveLoadTo(add(B.eye, mul(dir, tt)));
  } else { // along one axis: the mouse motion projected on the axis' screen direction
    const s = ((x - drag.m0[0]) * drag.v[0] + (y - drag.m0[1]) * drag.v[1]) / (drag.v[0] ** 2 + drag.v[1] ** 2);
    moveLoadTo(add(drag.p0, mul(drag.d, s)));
  }
});
const endDrag = e => { if (overlay.hasPointerCapture(e.pointerId)) overlay.releasePointerCapture(e.pointerId); overlay.classList.remove('dragging'); drag = null; };
overlay.addEventListener('pointerup', endDrag);
overlay.addEventListener('pointercancel', endDrag);
overlay.addEventListener('wheel', e => { e.preventDefault(); cam.dist = Math.min(8, Math.max(1.4, cam.dist * Math.exp(e.deltaY * 0.001))); pushCamera(); }, { passive: false });

$('toggle').addEventListener('click', () => {
  running = !running;
  M._tp_set_running(running ? 1 : 0);
  $('toggle').textContent = running ? 'Pause' : 'Run';
  $('toggle').classList.toggle('paused', !running);
  showStatus();
});
$('restart').addEventListener('click', () => { if (!busy) startScene(sceneIndex); });
sceneSel.addEventListener('change', () => {
  const q = new URLSearchParams(location.search); q.set('scene', sceneSel.value); history.replaceState(null, '', '?' + q.toString());
  if (!busy) startScene(SCENES.findIndex(s => s.key === sceneSel.value));
  else sceneSel.value = SCENES[sceneIndex].key;
});
init().catch(e => { console.error(e); fail('Error: ' + e.message); });
// for automated tests: the gizmo / footbridge screen geometry in CSS pixels of the stage
window.__gizmo = () => { const G = gizmoGeom(); return G && { c: G.c, tips: Object.fromEntries(G.axes.map(a => [a.axis, a.tip])) }; };
window.__footbridge = () => {
  const F = footbridgeGeom();
  return F && {
    points: fb.points.map(p => [...p]),
    clearBox: { ...fb.clearBox },
    handles: F.handles.map(h => ({ index: h.index, screen: h.screen.slice(0, 2) })),
    boxScreen: F.boxScreen ? F.boxScreen.slice(0, 2) : null,
    loadArrows: fb.loadGlyph?.arrows?.length || 0,
  };
};
