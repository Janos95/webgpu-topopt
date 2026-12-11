// Interactive 3D demo, page side: controls, status text, camera and the load gizmo (drawn on a 2D overlay canvas).
// The optimizer, the renderer and the frame scheduler are the C++ library in topopt_web.wasm (cpp/apps/web/main.cpp);
// every frame shows the optimizer's current iterate.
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
const cam = { az: 0.75, el: 0.36, dist: 3.1, fov: 32 };
let autoOrbit = qs.get('orbit') === '1', lastT = performance.now();
let load = null;
const sceneSel = $('scene');

function fail(text) { failed = true; busy = true; msg.textContent = text; msg.style.display = 'grid'; }
const pushCamera = () => M && M._tp_set_camera(cam.az, cam.el, cam.dist, cam.fov);

async function init() {
  if (!navigator.gpu) return fail('This demo needs WebGPU (Chrome, Edge or Safari 26+ on a desktop GPU).');
  M = await createTopopt();
  SCENES = JSON.parse(M.UTF8ToString(M._tp_scenes_json()));
  sceneSel.replaceChildren(...SCENES.map(s => new Option(s.name, s.key)));
  sceneIndex = Math.max(0, SCENES.findIndex(s => s.key === qs.get('scene')));
  sceneSel.value = SCENES[sceneIndex].key;
  statusPtr = M._malloc(16 * 8);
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
  M._tp_init(NY, sceneIndex, READBACK ? 1 : 0, qs.get('look') === 'classic' ? 1 : 0, TARGET_MS, MAXPIX, MANUAL_K);
}

function startScene(i) {
  busy = true;
  sceneIndex = i;
  const sc = SCENES[i];
  load = { ...sc.load };
  if (load.wz < 0) delete load.wz;
  Object.assign(cam, sc.cam);
  pushCamera();
  M._tp_start_scene(i);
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
  if (!failed) M._tp_frame(t);
}

function readStatus() {
  M._tp_status(statusPtr);
  const v = M.HEAPF64.subarray(statusPtr >> 3, (statusPtr >> 3) + 16);
  return { fps: v[0], updRate: v[1], rafRate: v[2], budget: v[3], kf: v[4], cEst: v[5] < 0 ? null : v[5], rEst: v[6] < 0 ? null : v[6], updates: v[7],
    stats: v[10] > 0 ? { J: v[8], volFrac: v[9], C: v[14], res: v[15] } : null, loadPad: v[13], encoded: v[12] };
}
function showStatus() {
  if (!M || failed) return;
  const s = readStatus();
  const parts = [running ? `${s.fps.toFixed(0)} frames/s · ${s.updRate.toFixed(0)} updates/s` : 'paused', `update ${s.updates}`];
  if (s.stats && isFinite(s.stats.volFrac) && !busy) parts.push(`${(100 * s.stats.volFrac).toFixed(1)}% material`);
  $('status').textContent = parts.join(' · ');
  // for automated tests
  window.__demo = { impl: 'cpp', loadPad: s.loadPad, load, fps: s.fps, rafRate: s.rafRate, budget: s.budget, kf: s.kf, cEst: s.cEst, rEst: s.rEst,
    updRate: s.updRate, updates: s.updates, encoded: s.encoded, stats: busy ? null : s.stats, sceneKey: SCENES[sceneIndex].key, NX, NY, NZ, busy, elapsed: (performance.now() - startT) / 1000 };
}

// ---- camera basis (as the renderer's setView) and projection to CSS pixels of the stage
const Lx = NX / NY, Lz = NZ / NY;
const sub = (a, b) => a.map((v, i) => v - b[i]), add = (a, b) => a.map((v, i) => v + b[i]), mul = (a, s) => a.map(v => v * s);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], nrm = a => mul(a, 1 / Math.hypot(...a));
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
function camBasis() {
  const tgt = [Lx / 2, 0.45, Lz / 2], c = Math.cos(cam.el);
  const eye = [tgt[0] + cam.dist * c * Math.sin(cam.az), tgt[1] + cam.dist * Math.sin(cam.el), tgt[2] + cam.dist * c * Math.cos(cam.az)];
  const fw = nrm(sub(tgt, eye)), rt = nrm(cross(fw, [0, 1, 0])), up = cross(rt, fw);
  const r = stage.getBoundingClientRect();
  return { eye, fw, rt, up, t: Math.tan(cam.fov * Math.PI / 360), W: r.width, H: r.height };
}
function project(B, p) {
  const q = sub(p, B.eye), z = dot(q, B.fw);
  if (z < 1e-3) return null;
  return [(dot(q, B.rt) / (z * B.t * B.W / B.H) + 1) / 2 * B.W, (1 - dot(q, B.up) / (z * B.t)) / 2 * B.H];
}
const rayDir = (B, x, y) => add(B.fw, add(mul(B.rt, (x / B.W * 2 - 1) * B.t * B.W / B.H), mul(B.up, (1 - y / B.H * 2) * B.t)));
const loadPoint = () => [load.cx * Lx, load.cy, load.cz * Lz];

// ---- load gizmo: three axis arrows (drag along x, y, z) and a center handle (drag in the view plane)
const AXES = [{ axis: 'x', d: [1, 0, 0], color: '#d0453c' }, { axis: 'y', d: [0, 1, 0], color: '#3a9a4a' }, { axis: 'z', d: [0, 0, 1], color: '#2a78d6' }];
const GZ = { len: 78, head: 12, center: 8 };
let drag = null, hover = null, gizmoUsed = false;
function gizmoGeom() {
  if (!load) return null;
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
function drawGizmo() {
  const dpr = overlay.width / Math.max(1, stage.getBoundingClientRect().width), g = overlay.getContext('2d');
  g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, overlay.width, overlay.height);
  if (busy) return;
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

// ---- pointer: gizmo handles move the load, anything else orbits; wheel zooms
overlay.addEventListener('pointerdown', e => {
  autoOrbit = false;
  overlay.setPointerCapture(e.pointerId);
  const [x, y] = localXY(e), h = busy ? null : hitGizmo(x, y);
  if (h) {
    gizmoUsed = true;
    drag = { axis: h.axis, p0: h.G.p, m0: [x, y], v: h.a?.v, d: h.a?.d };
  } else { drag = { orbit: true, last: [e.clientX, e.clientY] }; overlay.classList.add('dragging'); }
});
overlay.addEventListener('pointermove', e => {
  const [x, y] = localXY(e);
  if (!overlay.hasPointerCapture(e.pointerId) || !drag) {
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
// for automated tests: the gizmo's screen geometry in CSS pixels of the stage
window.__gizmo = () => { const G = gizmoGeom(); return G && { c: G.c, tips: Object.fromEntries(G.axes.map(a => [a.axis, a.tip])) }; };
