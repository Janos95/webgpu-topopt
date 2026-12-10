// Interactive 3D demo: phase-field topology optimization on a 3D grid (TopOpt3DFast) with a volume ray marcher
// (VolumeRendererFast), all on WebGPU. Every frame shows the optimizer's current iterate.
import { TopOpt3DFast, requestDevice3D } from '../src/topopt3d_fast.js';
import { VolumeRendererFast } from '../src/render3d_fast.js';

const qs = new URLSearchParams(location.search);
const $ = id => document.getElementById(id);

// grid: ?n=<nely> gives a 2n x n x n grid (default 128 -> 256x128x128; 256 -> 512x256x256)
const NY = [32, 64, 128, 192, 256].includes(+qs.get('n')) ? +qs.get('n') : 128, NX = 2 * NY, NZ = NY;
const resSel = $('res');
resSel.value = String(NY);
resSel.addEventListener('change', () => { const q = new URLSearchParams(location.search); q.set('n', resSel.value); location.search = q.toString(); });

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

// Updates per frame, possibly fractional (0.6 = an update in 3 of 5 frames, the others only render), chosen so a
// frame averages ~12.5 ms of GPU time: frame ms ~ render + k * update, both measured with timestamp queries
// (or wall time from submit to completion without them). ?k= fixes the rate.
const MANUAL_K = qs.has('k') ? Math.max(0.1, Math.min(16, +qs.get('k') || 1)) : null;
// The budget itself shrinks when frames get dropped (fewer frames than requestAnimationFrame offers, e.g. on a
// 120 Hz display or when the browser needs GPU time of its own) and grows back toward TARGET_MS otherwise.
const TARGET_MS = +(qs.get('budget') || 12.5);
let budget = TARGET_MS, rafCount = 0, rafRate = 60;
let kf = MANUAL_K ?? 1, acc = 0, cEst = null, rEst = null, encEma = null;
// ?readback=1: render into a buffer and blit through a 2D canvas (headless browsers without a GPU swap chain)
const READBACK = qs.get('readback') === '1';

const msg = $('msg'), canvas = $('gpu'), stage = $('stage');
let device, ctx, format, solver, R, rbBuf, rbBusy = false;
let running = true, busy = true, inflight = 0, frames = 0, fpsT0 = performance.now(), fps = 0;
let updates = 0, updT0 = performance.now(), updRate = 0, updCount = 0, stats = null, startT = 0, viewDirty = true;
// camera: slow automatic orbit until the user drags; drag = orbit, wheel = zoom
const cam = { az: 0.75, el: 0.36, dist: 3.1, fov: 32 };
let autoOrbit = !qs.has('still'), lastT = performance.now();

const TS = { qs: null, res: null, free: [] };
// an empty compute pass that only writes a timestamp (start or end of the frame's GPU work)
function stamp(enc, i) { enc.beginComputePass({ timestampWrites: i ? { querySet: TS.qs, endOfPassWriteIndex: 1 } : { querySet: TS.qs, beginningOfPassWriteIndex: 0 } }).end(); }

function fail(text) { msg.textContent = text; msg.style.display = 'grid'; }

async function init() {
  if (!navigator.gpu) return fail('This demo needs WebGPU (Chrome, Edge or Safari 26+ on a desktop GPU).');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return fail('No WebGPU adapter available.');
  device = await requestDevice3D(adapter);
  device.lost.then(i => { busy = true; running = false; fail('GPU device lost: ' + i.message + (NY >= 192 ? ' Try a smaller grid.' : '')); });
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
  solver = new TopOpt3DFast(device, NX, NY, NZ, { volPenalty: 20, eps: 1, gamma: gammaOf(SCENES[sceneKey].detail) });
  resize();
  new ResizeObserver(() => { clearTimeout(resize.t); resize.t = setTimeout(resize, 150); }).observe(stage);
  await startScene(sceneKey);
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
  solver.setParams({ gamma: gammaOf(sc.detail) });
  solver.setScene({ supports: sc.supports.map(s => ({ ...s, fix: 'xyz' })) });
  solver.setPatchLoad(sc.load);
  await solver.init();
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
  const s = Math.min(1, 1920 / W, 1080 / H); W = Math.round(W * s); H = Math.round(H * s);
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
  if (MANUAL_K === null) kf = Math.min(16, Math.max(0.1, (budget - (rEst ?? 1)) / cEst));
}

function loop(t) {
  requestAnimationFrame(loop);
  rafCount++;
  const dtw = Math.min(0.1, (t - lastT) / 1000); lastT = t;
  if (autoOrbit) { cam.az += 0.12 * dtw; viewDirty = true; }
  if (busy || !R || inflight >= 2) return;
  if (!running && !viewDirty) return;
  let kUsed = 0;
  if (running) { acc += kf; kUsed = Math.floor(acc); acc -= kUsed; }
  const tEnc0 = performance.now();
  const enc = device.createCommandEncoder();
  const tsBuf = running && TS.qs ? TS.free.pop() : null;
  if (tsBuf) stamp(enc, 0);
  for (let k = 0; k < kUsed; k++) solver.encodeStep(enc);
  const sc = SCENES[sceneKey];
  R.setView(cam, sc.load, sc.supports);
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
      if (fps < 0.92 * rafRate) budget = Math.max(Math.min(7, TARGET_MS), budget * 0.9);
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
  window.__demo = { fps, rafRate, budget, kf, cEst, rEst, encEma, updRate, updates, stats, sceneKey, NX, NY, NZ, elapsed: (performance.now() - startT) / 1000 };
}

// ---- camera interaction
canvas.addEventListener('pointerdown', e => { autoOrbit = false; canvas.setPointerCapture(e.pointerId); canvas.classList.add('dragging'); canvas._p = [e.clientX, e.clientY]; });
canvas.addEventListener('pointermove', e => {
  if (!canvas.hasPointerCapture(e.pointerId)) return;
  const [x0, y0] = canvas._p; canvas._p = [e.clientX, e.clientY];
  const s = 3.2 / stage.getBoundingClientRect().width;
  cam.az -= (e.clientX - x0) * s; cam.el = Math.min(1.45, Math.max(-0.3, cam.el + (e.clientY - y0) * s));
  viewDirty = true;
});
canvas.addEventListener('pointerup', e => { canvas.releasePointerCapture(e.pointerId); canvas.classList.remove('dragging'); });
canvas.addEventListener('wheel', e => { e.preventDefault(); cam.dist = Math.min(8, Math.max(1.4, cam.dist * Math.exp(e.deltaY * 0.001))); viewDirty = true; }, { passive: false });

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
