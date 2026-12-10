// Interactive 3D demo: phase-field topology optimization on a 3D grid (TopOpt3DFast) with a volume ray marcher
// (VolumeRendererFast), all on WebGPU. Every frame shows the optimizer's current iterate.
import { TopOpt3DFast, requestDevice3D } from '../src/topopt3d_fast.js';
import { VolumeRendererFast } from '../src/render3d_fast.js';

const qs = new URLSearchParams(location.search);
const $ = id => document.getElementById(id);

// grid: ?n=<nely> gives a 2n x n x n grid. Default 512x256x256 (~2.7 GiB of GPU memory, largest buffer ~400 MiB);
// when that does not fit (buffer limits, out-of-memory, lost device) the page reloads with ?n=128&fb=1.
const EXPLICIT_N = [32, 64, 128, 192, 256].includes(+qs.get('n'));
const NY = EXPLICIT_N ? +qs.get('n') : 256, NX = 2 * NY, NZ = NY;
let started = false;
function fallback(why) {
  console.warn('512x256x256 does not fit on this GPU (' + why + '); falling back to 256x128x128');
  const q = new URLSearchParams(location.search); q.set('n', '128'); q.set('fb', '1');
  location.replace('?' + q.toString());
}
const resSel = $('res');
resSel.value = String(NY);
resSel.addEventListener('change', () => { const q = new URLSearchParams(location.search); q.set('n', resSel.value); q.delete('fb'); location.search = q.toString(); });

// scenes in normalized coordinates (domain 2 x 1 x 1, y up); detail = perimeter weight on a log scale
const corners4 = f => [[0, 0], [0, 1], [1, 0], [1, 1]].map(([a, b]) => ({ rect: f(a, b) }));
const SCENES = {
  base: { name: 'Cantilever', supports: [{ rect: [0, 0, 0, 0, 1, 1] }], load: { cx: 0.92, cy: 0.5, cz: 0.5, w: 0.06, F: 1 }, detail: 0.3,
    cam: { el: 0.36, dist: 3.1 } },
  corners: { name: 'Four corner supports', supports: corners4((a, b) => [0, a ? 0.82 : 0, b ? 0.82 : 0, 0, a ? 1 : 0.18, b ? 1 : 0.18]),
    load: { cx: 0.92, cy: 0.5, cz: 0.5, w: 0.06, F: 1 }, detail: 0.45, cam: { el: 0.36, dist: 3.1 } },
  deck: { name: 'Bridge deck', supports: corners4((a, b) => [a ? 0.95 : 0, 0, b ? 0.9 : 0, a ? 1 : 0.05, 0, b ? 1 : 0.1]),
    load: { cx: 0.5, cy: 1, cz: 0.5, w: 0.96, wz: 0.96, F: 1 }, detail: 0.3, cam: { el: 0.30, dist: 3.8 } },
};
const gammaOf = t => 0.05 * (0.0002 / 0.05) ** t;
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
let device, ctx, format, solver, R, rbBuf, rbBusy = false;
let running = true, busy = true, inflight = 0, frames = 0, fpsT0 = performance.now(), fps = 0;
let updates = 0, updT0 = performance.now(), updRate = 0, updCount = 0, stats = null, startT = 0, viewDirty = true;
// camera: drag = orbit, wheel = zoom (?orbit=1: slow automatic orbit until the first drag)
const cam = { az: 0.75, el: 0.36, dist: 3.1, fov: 32 };
let autoOrbit = qs.get('orbit') === '1', lastT = performance.now();
// load: moved with the gizmo. After a move the design step runs without the active-set mask for a while: with
// E(phi) = Emin + phi^3 empty cells have zero compliance gradient, so the masked step cannot grow material toward a
// load that now sits in empty space; the unmasked (blurred) step can. Steps are still accepted only when they lower
// the surrogate, so the iteration stays monotone. The mask (better late convergence) comes back on once the
// objective has stalled: less than STALL_REL relative improvement over the last STALL_UPD updates (at least
// MIN_OFF_UPDATES after the last move). A fixed 300 updates was too short at 512x256x256: the design was still
// moving and then crawled (profiled in scratch/me/loadmove).
const STALL_UPD = 100, STALL_REL = 0.005, MIN_OFF_UPDATES = 150;
let load = null, pendingLoad = false, encoded = 0, maskOffAt = -1, jHist = [];

const TS = { qs: null, res: null, free: [] };
// an empty compute pass that only writes a timestamp (start or end of the frame's GPU work)
function stamp(enc, i) { enc.beginComputePass({ timestampWrites: i ? { querySet: TS.qs, endOfPassWriteIndex: 1 } : { querySet: TS.qs, beginningOfPassWriteIndex: 0 } }).end(); }

function fail(text) { msg.textContent = text; msg.style.display = 'grid'; }

async function init() {
  if (!navigator.gpu) return fail('This demo needs WebGPU (Chrome, Edge or Safari 26+ on a desktop GPU).');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return fail('No WebGPU adapter available.');
  device = await requestDevice3D(adapter);
  device.lost.then(i => {
    busy = true; running = false;
    if (!EXPLICIT_N && !started) return fallback('device lost: ' + i.message);
    fail('GPU device lost: ' + i.message + (NY >= 192 ? ' Try a smaller grid.' : ''));
  });
  const need = 3 * (NX + 1) * (NY + 1) * (NZ + 1) * 4; // one nodal vector, the largest buffer
  if (!EXPLICIT_N && (device.limits.maxBufferSize < need || device.limits.maxStorageBufferBindingSize < need)) return fallback('buffer limits');
  // frame GPU time from timestamp queries when available (wall time from submit to completion otherwise)
  if (device.features.has('timestamp-query')) {
    TS.qs = device.createQuerySet({ type: 'timestamp', count: 2 });
    TS.res = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    TS.free = [0, 1, 2, 3].map(() => device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
  }
  device.onuncapturederror = e => console.error('GPU error:', e.error?.message);
  format = READBACK ? 'rgba8unorm' : navigator.gpu.getPreferredCanvasFormat();
  if (READBACK) ctx = canvas.getContext('2d');
  else { ctx = canvas.getContext('webgpu'); ctx.configure({ device, format, alphaMode: 'opaque' }); }
  msg.textContent = `Allocating the ${NX}×${NY}×${NZ} grid…`;
  await new Promise(r => setTimeout(r, 0));
  if (!EXPLICIT_N) { device.pushErrorScope('out-of-memory'); device.pushErrorScope('validation'); }
  // adaptiveState 2: a second state step in updates where the design is waiting for the state (gate closed); after a
  // load move this halves the updates the design needs to follow (profiled in scratch/me/loadmove)
  solver = new TopOpt3DFast(device, NX, NY, NZ, { volPenalty: 20, eps: 1, adaptiveState: 2, gamma: gammaOf(SCENES[sceneKey].detail) });
  resize();
  new ResizeObserver(() => { clearTimeout(resize.t); resize.t = setTimeout(resize, 150); }).observe(stage);
  await startScene(sceneKey);
  if (!EXPLICIT_N) {
    const ve = await device.popErrorScope(), oom = await device.popErrorScope();
    if (oom || ve) return fallback((oom || ve).message);
  }
  started = true;
  $('toggle').disabled = false; $('restart').disabled = false;
  requestAnimationFrame(loop);
  setInterval(readStats, 500);
}

async function startScene(key) {
  busy = true;
  await device.queue.onSubmittedWorkDone();
  sceneKey = key;
  const sc = SCENES[key];
  msg.textContent = 'Setting up the scene…'; msg.style.display = 'grid';
  await new Promise(r => setTimeout(r, 0));
  solver.setParams({ gamma: gammaOf(sc.detail), sdsMask: true });
  solver.setScene({ supports: sc.supports.map(s => ({ ...s, fix: 'xyz' })) });
  load = { ...sc.load }; pendingLoad = false;
  solver.setPatchLoad(load);
  await solver.init();
  // compile both design-step variants now, so the first load move does not stall a frame
  solver.setParams({ sdsMask: false }); solver.phasesMM();
  solver.setParams({ sdsMask: true }); solver.phasesMM();
  encoded = 0; maskOffAt = -1; jHist = [];
  Object.assign(cam, sc.cam);
  updates = 0; stats = null; startT = performance.now();
  acc = 0;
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
  canvas.width = W; canvas.height = H;
  const old = R;
  R = new VolumeRendererFast(device, solver, { width: W, height: H, smooth: 1 });
  if (old) for (const v of Object.values(old)) if (v instanceof GPUBuffer || v instanceof GPUTexture) v.destroy();
  if (READBACK) { rbBuf?.destroy(); rbBuf = device.createBuffer({ size: W * H * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }); rbBusy = false; }
  viewDirty = true;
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
    if (solver.o.sdsMask) solver.setParams({ sdsMask: false });
    maskOffAt = encoded; jHist = []; pendingLoad = false; viewDirty = true;
  } else if (!solver.o.sdsMask && !drag?.axis && encoded - maskOffAt > MIN_OFF_UPDATES && stalled()) solver.setParams({ sdsMask: true });
  if (!running && !viewDirty) return;
  let kUsed = 0;
  if (running) { acc += kf; kUsed = Math.floor(acc); acc -= kUsed; }
  const tEnc0 = performance.now();
  const enc = device.createCommandEncoder();
  const tsBuf = running && TS.qs ? TS.free.pop() : null;
  if (tsBuf) stamp(enc, 0);
  for (let k = 0; k < kUsed; k++) solver.encodeStep(enc);
  encoded += kUsed;
  R.setView(cam, load, SCENES[sceneKey].supports);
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
  if (!busy) {
    stats = solver.objFromS(S);
    if (isFinite(stats.J) && stats.J > 0) { jHist.push({ u: updates, J: stats.J }); if (jHist.length > 64) jHist.shift(); }
  }
  statsBusy = false;
  showStatus();
}
// objective stalled: the newest J sample improved by less than STALL_REL on the newest sample >= STALL_UPD updates older
function stalled() {
  if (jHist.length < 2) return false;
  const now = jHist[jHist.length - 1];
  let old = null;
  for (let i = jHist.length - 2; i >= 0; i--) if (now.u - jHist[i].u >= STALL_UPD) { old = jHist[i]; break; }
  return old !== null && (old.J - now.J) / now.J < STALL_REL;
}
function showStatus() {
  if (!solver) return;
  const parts = [running ? `${fps.toFixed(0)} frames/s · ${updRate.toFixed(0)} updates/s` : 'paused',
    `update ${updates}`];
  if (stats && isFinite(stats.volFrac)) parts.push(`${(100 * stats.volFrac).toFixed(1)}% material`);
  if (qs.get('fb') === '1') parts.push('512×256×256 did not fit on this GPU');
  $('status').textContent = parts.join(' · ');
  window.__demo = { sdsMask: solver.o.sdsMask, jHist: jHist.length, load, fps, rafRate, budget, kf, cEst, rEst, encEma, updRate, updates, stats, sceneKey, NX, NY, NZ, elapsed: (performance.now() - startT) / 1000 };
}

// ---- camera basis (as in VolumeRendererFast.setView) and projection to CSS pixels of the stage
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
  pendingLoad = true; viewDirty = true;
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
    viewDirty = true;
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
init().catch(e => { console.error(e); fail('Error: ' + e.message); });
// for automated tests: the gizmo's screen geometry in CSS pixels of the stage
window.__gizmo = () => { const G = gizmoGeom(); return G && { c: G.c, tips: Object.fromEntries(G.axes.map(a => [a.axis, a.tip])) }; };
