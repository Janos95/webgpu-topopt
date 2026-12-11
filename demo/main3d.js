// Interactive 3D demo: phase-field topology optimization on a 3D grid (TopOpt3DFast) with a volume ray marcher
// (VolumeRendererFast), all on WebGPU. Every frame shows the optimizer's current iterate.
import { TopOpt3DFast, requestDevice3D } from '../src/topopt3d_fast.js';
import { VolumeRendererFast } from '../src/render3d_fast.js';
import { buildFootbridgePrimitives, defaultFootbridgeConfig, sampleDistributedLoad, sampleSpline } from '../src/footbridge.js';

const qs = new URLSearchParams(location.search);
const $ = id => document.getElementById(id);

// grid: ?n=<nely> gives a 2n x n x n grid (default 512x256x256, ~2.7 GiB of GPU memory).
const NY = [32, 64, 128, 192, 256].includes(+qs.get('n')) ? +qs.get('n') : 256, NX = 2 * NY, NZ = NY;
const Lx = NX / NY, Lz = NZ / NY;
const resSel = $('res');
resSel.value = String(NY);
resSel.addEventListener('change', () => { const q = new URLSearchParams(location.search); q.set('n', resSel.value); location.search = q.toString(); });

// scenes in normalized coordinates (domain 2 x 1 x 1, y up); gamma tuned for eps=0.95 (r < 1/8 at 512)
const corners4 = f => [[0, 0], [0, 1], [1, 0], [1, 1]].map(([a, b]) => ({ rect: f(a, b) }));
const FB0 = defaultFootbridgeConfig(Lx, Lz);
const SCENES = {
  base: { name: 'Cantilever', supports: [{ rect: [0, 0, 0, 0, 1, 1] }], load: { cx: 0.92, cy: 0.5, cz: 0.5, w: 0.06, F: 1 }, gamma: 0.35, volPenalty: 36,
    cam: { az: 0.75, el: 0.36, dist: 3.1, target: null } },
  corners: { name: 'Four corner supports', supports: corners4((a, b) => [0, a ? 0.82 : 0, b ? 0.82 : 0, 0, a ? 1 : 0.18, b ? 1 : 0.18]),
    load: { cx: 0.92, cy: 0.5, cz: 0.5, w: 0.06, F: 1 }, gamma: 0.18, volPenalty: 36, cam: { az: 0.75, el: 0.36, dist: 3.1, target: null } },
  deck: { name: 'Bridge deck', supports: corners4((a, b) => [a ? 0.95 : 0, 0, b ? 0.9 : 0, a ? 1 : 0.05, 0, b ? 1 : 0.1]),
    load: { cx: 0.5, cy: 1, cz: 0.5, w: 0.96, wz: 0.96, F: 1 }, gamma: 0.14, volPenalty: 36, loadPad: 2, cam: { az: 0.75, el: 0.30, dist: 3.8, target: null } },
  footbridge: { name: 'Footbridge', kind: 'footbridge', supports: FB0.supports, gamma: FB0.gamma, volPenalty: FB0.volPenalty,
    cam: { ...FB0.cam } },
};
let sceneKey = SCENES[qs.get('scene')] ? qs.get('scene') : 'base';
const sceneSel = $('scene');
sceneSel.value = sceneKey;

// Updates per frame: at least one, so the solver always runs at full speed (when one update does not fit in a
// frame, e.g. on the 512 grid or a slow GPU, the frame rate drops instead). More than one only while the frame stays
// within TARGET_MS of GPU time (frame ms ~ render + k * update, measured with timestamp queries, or wall time from
// submit to completion without them); the cap keeps rendering and input responsive, because queued GPU work cannot be
// interrupted. TARGET_MS shrinks when frames get dropped (e.g. a 120 Hz display) and grows back otherwise.
// ?k= fixes the rate (fractional values allowed), ?budget= sets TARGET_MS.
const MANUAL_K = qs.has('k') ? Math.max(0.1, Math.min(16, +qs.get('k') || 1)) : null;
const TARGET_MS = +(qs.get('budget') || 14), MAXPIX = +(qs.get('maxpix') || 1.0e6);
let budget = TARGET_MS, rafCount = 0, rafRate = 60;
let kf = MANUAL_K ?? 1, acc = 0, cEst = null, rEst = null, encEma = null;
// ?readback=1: render into a buffer and blit through a 2D canvas (headless browsers without a GPU swap chain)
const READBACK = qs.get('readback') === '1';

const msg = $('msg'), canvas = $('gpu'), overlay = $('overlay'), stage = $('stage');
let device, ctx, format, solver, solverIsFB = false, R, rbBuf, rbBusy = false;
let running = true, busy = true, inflight = 0, frames = 0, fpsT0 = performance.now(), fps = 0;
let updates = 0, updT0 = performance.now(), updRate = 0, updCount = 0, stats = null, startT = 0, viewDirty = true;
// camera: drag = orbit, wheel = zoom (?orbit=1: slow automatic orbit until the first drag)
const cam = { az: 0.75, el: 0.36, dist: 3.1, fov: 32, target: null };
let autoOrbit = qs.get('orbit') === '1', lastT = performance.now();
// load (standard scenes) and footbridge state (spline control points + clearance box)
let load = null, pendingLoad = false;
let fb = null, pendingFB = false;

const TS = { qs: null, res: null, free: [] };
// an empty compute pass that only writes a timestamp (start or end of the frame's GPU work)
function stamp(enc, i) { enc.beginComputePass({ timestampWrites: i ? { querySet: TS.qs, endOfPassWriteIndex: 1 } : { querySet: TS.qs, beginningOfPassWriteIndex: 0 } }).end(); }

let failed = false;
function fail(text) { failed = true; busy = true; running = false; msg.textContent = text; msg.style.display = 'grid'; }

function createSolverFor(sc) {
  const isFB = sc.kind === 'footbridge';
  solverIsFB = isFB;
  // Thin cantilevered spline ribbons need f32 Krylov/MG state vectors during live drags; standard scenes keep f16Fast defaults.
  const opts = isFB
    ? { gamma: sc.gamma, volPenalty: sc.volPenalty, packMG: false, packL0Z: false, packP: false }
    : { gamma: sc.gamma, loadPad: sc.loadPad || 0 };
  return new TopOpt3DFast(device, NX, NY, NZ, opts);
}

function recreateRenderer(W, H) {
  canvas.width = W; canvas.height = H;
  const old = R;
  // ?look=classic: the earlier flat shading instead of the studio look (soft shadow, ambient occlusion, floor)
  R = new VolumeRendererFast(device, solver, { width: W, height: H, smooth: 0, look: qs.get('look') === 'classic' ? 'classic' : 'studio' });
  if (old) for (const v of Object.values(old)) if (v instanceof GPUBuffer || v instanceof GPUTexture) v.destroy();
  if (READBACK) { rbBuf?.destroy(); rbBuf = device.createBuffer({ size: W * H * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }); rbBusy = false; }
  viewDirty = true;
}

function buildFBPrims() {
  return buildFootbridgePrimitives({
    points: fb.points,
    deckWidth: fb.deckWidth,
    deckThickness: fb.deckThickCells / NY,
    headroom: fb.headroom,
    headroomWidthFrac: fb.headroomWidthFrac,
    segments: fb.segments,
    clearBox: fb.clearBox,
  });
}

async function init() {
  if (!navigator.gpu) return fail('This demo needs WebGPU (Chrome, Edge or Safari 26+ on a desktop GPU).');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return fail('No WebGPU adapter available.');
  device = await requestDevice3D(adapter);
  device.lost.then(i => fail('GPU device lost: ' + i.message + (NY >= 192 ? ' Try a smaller grid from the Grid selector.' : '')));
  // frame GPU time from timestamp queries when available (wall time from submit to completion otherwise)
  if (device.features.has('timestamp-query')) {
    TS.qs = device.createQuerySet({ type: 'timestamp', count: 2 });
    TS.res = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    TS.free = [0, 1, 2, 3].map(() => device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
  }
  device.onuncapturederror = e => {
    console.error('GPU error:', e.error?.message);
    if (busy && !failed) fail(`Could not allocate the ${NX}×${NY}×${NZ} grid on this GPU. Try a smaller grid from the Grid selector.`);
  };
  format = READBACK ? 'rgba8unorm' : navigator.gpu.getPreferredCanvasFormat();
  if (READBACK) ctx = canvas.getContext('2d');
  else { ctx = canvas.getContext('webgpu'); ctx.configure({ device, format, alphaMode: 'opaque' }); }
  msg.textContent = `Allocating the ${NX}×${NY}×${NZ} grid…`;
  await new Promise(r => setTimeout(r, 0));
  solver = createSolverFor(SCENES[sceneKey]);
  resize();
  new ResizeObserver(() => { clearTimeout(resize.t); resize.t = setTimeout(resize, 150); }).observe(stage);
  await startScene(sceneKey);
  if (failed) return;
  $('toggle').disabled = false; $('restart').disabled = false;
  requestAnimationFrame(loop);
  setInterval(readStats, 500);
}

async function startScene(key) {
  busy = true;
  await device.queue.onSubmittedWorkDone();
  sceneKey = key;
  const sc = SCENES[key];
  const isFB = sc.kind === 'footbridge';
  msg.textContent = 'Setting up the scene…'; msg.style.display = 'grid';
  await new Promise(r => setTimeout(r, 0));
  if (isFB !== solverIsFB) {
    const oldW = R?.W || canvas.width || 640, oldH = R?.H || canvas.height || 360;
    solver.destroy();
    solver = createSolverFor(sc);
    recreateRenderer(oldW, oldH);
  }
  solver.setParams({ gamma: sc.gamma, volPenalty: sc.volPenalty ?? 36, loadPad: sc.loadPad || 0 });
  solver.setScene({ supports: sc.supports.map(s => ({ ...s, fix: 'xyz' })) });
  pendingLoad = false; pendingFB = false; drag = null; hover = null;
  if (isFB) {
    const cfg = defaultFootbridgeConfig(Lx, Lz);
    fb = {
      ...cfg,
      points: cfg.points.map(p => [...p]),
      clearBox: { ...cfg.clearBox },
      loadGlyphOpts: { ...cfg.loadGlyph },
    };
    const built = buildFBPrims();
    fb.samples = built.samples;
    fb.loadGlyph = sampleDistributedLoad(fb.points, fb.loadGlyphOpts);
    load = { mode: 'ribbon', arrows: false };
    solver.setPrimitives(built.prims, { ribbonLoad: true, totalF: fb.totalF });
  } else {
    fb = null;
    if (solver.useRegions || solver.useRibbonLoad) solver.clearRegions();
    load = { ...sc.load };
    solver.setPatchLoad(load);
  }
  await solver.init();
  solver.phasesMM();
  cam.az = sc.cam.az ?? 0.75;
  cam.el = sc.cam.el ?? 0.36;
  cam.dist = sc.cam.dist ?? 3.1;
  cam.fov = sc.cam.fov ?? 32;
  cam.target = sc.cam.target ? [...sc.cam.target] : null;
  updates = 0; stats = null; startT = performance.now();
  acc = 0;
  if (failed) return;
  msg.style.display = 'none';
  if (R) R.needVolume = true;
  viewDirty = true; busy = false;
  showStatus();
}

function resize() {
  const r = stage.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
  let W = Math.max(64, Math.round(r.width * dpr)), H = Math.max(36, Math.round(r.height * dpr));
  // the ray marcher's cost scales with pixels (and is highest while the early design is still gray), so the internal
  // resolution is capped at ~1 megapixel (?maxpix=) and the canvas is upscaled; on a 2x display this keeps rendering
  // at a quarter of the cost
  const s = Math.min(1, Math.sqrt(MAXPIX / (W * H))); W = Math.round(W * s); H = Math.round(H * s);
  overlay.width = Math.round(r.width * dpr); overlay.height = Math.round(r.height * dpr);
  if (R && R.W === W && R.H === H) return;
  recreateRenderer(W, H);
}

// ms: GPU time of a frame that ran k updates and rendered
function adaptUpdates(ms, k) {
  if (!(ms > 0) || ms > 500) return;
  if (k === 0) { rEst = rEst === null ? ms : 0.9 * rEst + 0.1 * ms; return; }
  const c = Math.max(0.1, (ms - (rEst ?? 1)) / k);
  cEst = cEst === null ? c : 0.9 * cEst + 0.1 * c;
  if (MANUAL_K === null) kf = Math.min(16, Math.max(1, (budget - (rEst ?? 1)) / cEst));
}

function loop(t) {
  requestAnimationFrame(loop);
  rafCount++;
  const dtw = Math.min(0.1, (t - lastT) / 1000); lastT = t;
  if (autoOrbit) { cam.az += 0.12 * dtw; viewDirty = true; }
  drawGizmo();
  if (busy || !R || inflight >= 2) return;
  if (pendingLoad) {
    solver.setPatchLoad(load);
    pendingLoad = false; viewDirty = true; R.needVolume = true;
  }
  const hasPendingFB = !!(fb && pendingFB);
  if (!running && !viewDirty && !hasPendingFB) return;
  let kUsed = 0;
  if (running) { acc += kf; kUsed = Math.floor(acc); acc -= kUsed; }
  const tEnc0 = performance.now();
  const enc = device.createCommandEncoder();
  const tsBuf = running && TS.qs ? TS.free.pop() : null;
  if (tsBuf) stamp(enc, 0);
  if (hasPendingFB) {
    const built = buildFBPrims();
    fb.samples = built.samples;
    solver.setPrimitives(built.prims, { ribbonLoad: true, totalF: fb.totalF, encode: enc });
    pendingFB = false; viewDirty = true; R.needVolume = true;
  }
  for (let k = 0; k < kUsed; k++) solver.encodeStep(enc);
  if (fb) {
    const hlBox = !!(drag?.fbBox || hover === 'fb-box');
    R.setView(cam, load, SCENES[sceneKey].supports, { clearBox: { ...fb.clearBox, highlight: hlBox } });
  } else {
    R.setView(cam, load, SCENES[sceneKey].supports);
  }
  // the volume (display blur, gradient, bricks) is rebuilt only when phi changed; camera-only frames just march
  const volume = kUsed > 0 || R.needVolume !== false;
  if (READBACK) {
    R.encode(enc, { volume });
    if (!rbBusy) enc.copyBufferToBuffer(R.out, 0, rbBuf, 0, R.W * R.H * 4);
  } else R.encodeTo(enc, ctx.getCurrentTexture().createView(), format, { volume });
  R.needVolume = false;
  viewDirty = false;
  if (tsBuf) { stamp(enc, 1); enc.resolveQuerySet(TS.qs, 0, 2, TS.res, 0); enc.copyBufferToBuffer(TS.res, 0, tsBuf, 0, 16); }
  const tSubmit = performance.now();
  device.queue.submit([enc.finish()]);
  const encMs = performance.now() - tEnc0; encEma = encEma === null ? encMs : 0.9 * encEma + 0.1 * encMs;
  if (READBACK && !rbBusy) {
    rbBusy = true;
    const W = R.W, H = R.H, buf = rbBuf;
    buf.mapAsync(GPUMapMode.READ).then(() => {
      const img = new ImageData(new Uint8ClampedArray(buf.getMappedRange().slice(0)), W, H);
      buf.unmap(); ctx.putImageData(img, 0, 0); rbBusy = false;
    }).catch(() => { rbBusy = false; });
  }
  inflight++;
  device.queue.onSubmittedWorkDone().then(() => {
    inflight--;
    frames++; updates += kUsed; updCount += kUsed;
    if (!TS.qs && running) adaptUpdates(performance.now() - tSubmit, kUsed);
  });
  if (tsBuf) tsBuf.mapAsync(GPUMapMode.READ).then(() => {
    const t = new BigInt64Array(tsBuf.getMappedRange());
    const ms = Number(t[1] - t[0]) / 1e6;
    tsBuf.unmap(); TS.free.push(tsBuf);
    if (ms > 0) adaptUpdates(ms, kUsed);
  }).catch(() => {});
  const now = performance.now();
  if (now - fpsT0 > 500) {
    const dt = now - fpsT0;
    fps = frames * 1000 / dt; updRate = updCount * 1000 / dt; rafRate = rafCount * 1000 / dt;
    if (running && !busy && MANUAL_K === null) {
      if (fps < 0.92 * rafRate) budget = Math.max(Math.min(6, TARGET_MS), budget * 0.9);
      else if (fps > 0.97 * rafRate) budget = Math.min(TARGET_MS, budget + 0.25);
    }
    frames = 0; updCount = 0; rafCount = 0; fpsT0 = now; showStatus();
  }
}

// occasional non-blocking readback of the solver's statistics slots (objective estimate, material fraction)
let statsBusy = false, statsBuf;
async function readStats() {
  if (statsBusy || busy || !solver) return;
  statsBusy = true;
  const n = solver.Srb.size;
  statsBuf ||= device.createBuffer({ size: n, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(solver.S, 0, statsBuf, 0, n);
  device.queue.submit([enc.finish()]);
  await statsBuf.mapAsync(GPUMapMode.READ);
  const S = new Float32Array(statsBuf.getMappedRange().slice(0));
  statsBuf.unmap();
  if (!busy) stats = solver.objFromS(S);
  statsBusy = false;
  showStatus();
}
function showStatus() {
  if (!solver) return;
  const parts = [running ? `${fps.toFixed(0)} frames/s · ${updRate.toFixed(0)} updates/s` : 'paused',
    `update ${updates}`];
  if (stats && isFinite(stats.volFrac)) parts.push(`${(100 * stats.volFrac).toFixed(1)}% material`);
  $('status').textContent = parts.join(' · ');
  window.__demo = { loadPad: solver.o.loadPad, load, fps, rafRate, budget, kf, cEst, rEst, encEma, updRate, updates, stats, sceneKey, NX, NY, NZ, elapsed: (performance.now() - startT) / 1000 };
}

// ---- camera basis (as in VolumeRendererFast.setView) and projection to CSS pixels of the stage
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

// ---- load gizmo (standard scenes) + footbridge spline & clearance-box handles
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

function footbridgeGeom() {
  if (!fb) return null;
  const B = camBasis();
  const samples2d = (fb.samples || sampleSpline(fb.points, fb.segments)).map(p => project(B, p));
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

function drawDistributedLoad2D(g, B, lg) {
  if (!lg || !lg.arrows?.length) return;
  const strokePolyline = (pts3, alpha) => {
    const p2 = pts3.map(p => project(B, p)).filter(Boolean);
    if (p2.length < 2) return;
    g.beginPath(); g.moveTo(p2[0][0], p2[0][1]);
    for (let i = 1; i < p2.length; i++) g.lineTo(p2[i][0], p2[i][1]);
    g.strokeStyle = `rgba(192,92,86,${(0.58 * alpha).toFixed(3)})`;
    g.lineWidth = 1.35; g.lineCap = 'round'; g.lineJoin = 'round'; g.stroke();
  };
  if (lg.rail?.length > 1) strokePolyline(lg.rail, 1.0);
  if (lg.outerRails?.length) {
    for (const seg of lg.outerRails) if (seg.pts?.length > 1 && seg.alpha > 0.02) strokePolyline(seg.pts, seg.alpha);
  }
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
    drawSphereHandle(g, F.boxScreen[0], F.boxScreen[1], 8, {
      fill: '#fff4eb', rim: '#c34c10', accent: '#e66016', active, hoverOn,
    });
  }
  if (!gizmoUsed && F.handles.length) {
    const midH = F.handles[Math.floor(F.handles.length / 2)];
    const topRef = fb.loadGlyph?.rail?.length
      ? project(F.B, fb.loadGlyph.rail[Math.floor(fb.loadGlyph.rail.length / 2)])
      : null;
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
  pendingLoad = true; viewDirty = true;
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
      drag = h.kind === 'handle'
        ? { fbHandle: h.index, p0: h.p, m0: [x, y] }
        : { fbBox: true, p0: h.p, m0: [x, y] };
      viewDirty = true;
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
      const next = h ? (h.kind === 'box' ? 'fb-box' : `fb-${h.index}`) : null;
      if (next !== hover) { hover = next; viewDirty = true; }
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
    viewDirty = true;
  } else if (drag.fbHandle !== undefined) {
    const B = camBasis(), dir = rayDir(B, x, y), tt = dot(sub(drag.p0, B.eye), B.fw) / dot(dir, B.fw);
    const p = add(B.eye, mul(dir, tt));
    fb.points[drag.fbHandle] = [
      Math.min(Lx - 0.16, Math.max(0.16, p[0])),
      Math.min(0.98, Math.max(0.24, p[1])),
      Math.min(Lz - 0.16, Math.max(0.16, p[2])),
    ];
    fb.samples = sampleSpline(fb.points, fb.segments);
    fb.loadGlyph = sampleDistributedLoad(fb.points, fb.loadGlyphOpts);
    pendingFB = true; viewDirty = true;
  } else if (drag.fbBox) {
    const B = camBasis(), dir = rayDir(B, x, y), tt = dot(sub(drag.p0, B.eye), B.fw) / dot(dir, B.fw);
    const p = add(B.eye, mul(dir, tt));
    fb.clearBox.cx = Math.min(Lx - 0.25, Math.max(0.25, p[0]));
    fb.clearBox.cy = Math.min(0.75, Math.max(fb.clearBox.sy / 2, p[1]));
    fb.clearBox.cz = Math.min(Lz + 0.75, Math.max(-0.55, p[2]));
    pendingFB = true; viewDirty = true;
  } else if (drag.axis === 'free') { // stay in the plane through the start point, facing the camera
    const B = camBasis(), dir = rayDir(B, x, y), tt = dot(sub(drag.p0, B.eye), B.fw) / dot(dir, B.fw);
    moveLoadTo(add(B.eye, mul(dir, tt)));
  } else { // along one axis: the mouse motion projected on the axis' screen direction
    const s = ((x - drag.m0[0]) * drag.v[0] + (y - drag.m0[1]) * drag.v[1]) / (drag.v[0] ** 2 + drag.v[1] ** 2);
    moveLoadTo(add(drag.p0, mul(drag.d, s)));
  }
});
const endDrag = e => { if (overlay.hasPointerCapture(e.pointerId)) overlay.releasePointerCapture(e.pointerId); overlay.classList.remove('dragging'); drag = null; viewDirty = true; };
overlay.addEventListener('pointerup', endDrag);
overlay.addEventListener('pointercancel', endDrag);
overlay.addEventListener('wheel', e => { e.preventDefault(); cam.dist = Math.min(8, Math.max(1.4, cam.dist * Math.exp(e.deltaY * 0.001))); viewDirty = true; }, { passive: false });

$('toggle').addEventListener('click', () => {
  running = !running;
  $('toggle').textContent = running ? 'Pause' : 'Run';
  $('toggle').classList.toggle('paused', !running);
  showStatus();
});
$('restart').addEventListener('click', () => { if (!busy) startScene(sceneKey).catch(e => fail('Error: ' + e.message)); });
sceneSel.addEventListener('change', () => {
  const q = new URLSearchParams(location.search); q.set('scene', sceneSel.value); history.replaceState(null, '', '?' + q.toString());
  if (!busy) startScene(sceneSel.value).catch(e => fail('Error: ' + e.message));
});
init().catch(e => {
  console.error(e);
  if (!failed) fail(NY >= 192 ? `Could not allocate the ${NX}×${NY}×${NZ} grid (${e.message}). Try a smaller grid from the Grid selector.` : 'Error: ' + e.message);
});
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
