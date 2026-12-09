// Interactive demo: 2048x1024 phase-field topology optimization on a single grid, all on WebGPU.
import { SingleLevel } from '../src/multilevel.js';

const qs = new URLSearchParams(location.search);
const NY = Math.max(128, Math.min(2048, +(qs.get('ny') || 512))), NX = 2 * NY; // default 1024x512; ?ny=1024 for 2048x1024 on desktop GPUs
const $ = id => document.getElementById(id);
// resolution picker: reloads the page with ?ny= (keeps the other query parameters)
const resSel = $('res');
if (![...resSel.options].some(o => +o.value === NY)) resSel.add(new Option(`${NX}×${NY}`, NY));
resSel.value = String(NY);
resSel.addEventListener('change', () => { const q = new URLSearchParams(location.search); q.set('ny', resSel.value); location.search = q.toString(); });
const msg = $('msg'), gpuCanvas = $('gpu'), overlay = $('overlay'), stage = $('stage');
const load = { cx: 0.92, cy: 0.5, w: +$('width').value, F: 1 };
// detail slider t in [0,1] -> perimeter weight gamma, log scale from 0.05 (coarse) to 0.0002 (fine trusses)
const G_HI = 0.05, G_LO = 0.0002;
const gammaOf = t => G_HI * (G_LO / G_HI) ** t;
if (qs.get('gamma')) $('detail').value = Math.log(+qs.get('gamma') / G_HI) / Math.log(G_LO / G_HI);
let running = true, solver, device, ctx, pipeline, bindGroup, viewU;
let pendingLoad = true, inflight = 0, frames = 0, fpsT0 = performance.now(), fps = 0, volFrac = null;
// adaptive updates/frame targeting ~10.5–12.8 ms GPU/frame; ?k= overrides manually
const MANUAL_K = qs.has('k') ? Math.max(1, Math.min(12, +qs.get('k') || 2)) : null;
const ADAPT = { upMs: 10.5, dnMs: 12.8, panicMs: 15.0, minK: 1, maxK: 10 };
let gpuEma = null, adaptCool = 8, adaptWarm = 4, blockedK = Infinity, blockedAtMs = 0;
// ?readback=1: render offscreen and blit through a 2D canvas (for headless browsers without a GPU swap chain)
const READBACK = qs.get('readback') === '1';
let rbTex, rbBuf, rbBusy = false, rbW = 0, rbH = 0;

function fail(text) { msg.textContent = text; msg.style.display = 'grid'; }

async function init() {
  if (!navigator.gpu) return fail('This demo needs WebGPU (Chrome, Edge or Safari 26+ on a desktop GPU).');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return fail('No WebGPU adapter available.');
  const L = adapter.limits;
  device = await adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
      maxBufferSize: L.maxBufferSize,
      maxComputeWorkgroupStorageSize: Math.min(L.maxComputeWorkgroupStorageSize, 32768),
    },
  });
  device.lost.then(i => fail('GPU device lost: ' + i.message));
  const format = READBACK ? 'rgba8unorm' : navigator.gpu.getPreferredCanvasFormat();
  if (READBACK) ctx = gpuCanvas.getContext('2d');
  else { ctx = gpuCanvas.getContext('webgpu'); ctx.configure({ device, format, alphaMode: 'opaque' }); }

  msg.textContent = 'Setting up the solver…';
  // design updates per frame: starts at 2 and adapts to GPU headroom (~10–12 ms/frame); ?k= overrides manually.
  // Design direction: symmetric-filtered, trust-region-scaled gradient ('sds', see src/topopt2d.js) - smooth fronts,
  // no detached shells / thin void strips.
  solver = new SingleLevel(device, NX, NY, { updates: MANUAL_K ?? 2, opts: { volPenalty: 3, rebuildEvery: 4, gamma: gammaOf(+$('detail').value) } });
  await solver.init({ loads: [], supports: [{ rect: [0, 0, 0, 1], fix: 'xy' }] }, load);

  // render: bilinear lookup of the fine phase field, drawn as ink on paper
  viewU = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const module = device.createShaderModule({ code: `
struct V { w: f32, h: f32, nx: f32, ny: f32 };
@group(0) @binding(0) var<uniform> v: V;
@group(0) @binding(1) var<storage, read> phi: array<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(p[i], 0.0, 1.0);
}
fn at(x: i32, y: i32) -> f32 {
  let cx = clamp(x, 0, i32(v.nx) - 1); let cy = clamp(y, 0, i32(v.ny) - 1);
  return phi[u32(cy) * u32(v.nx) + u32(cx)];
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let X = pos.x / v.w * v.nx - 0.5;
  let Y = (1.0 - pos.y / v.h) * v.ny - 0.5;
  let x0 = i32(floor(X)); let y0 = i32(floor(Y)); let tx = X - floor(X); let ty = Y - floor(Y);
  let a = mix(mix(at(x0, y0), at(x0 + 1, y0), tx), mix(at(x0, y0 + 1), at(x0 + 1, y0 + 1), tx), ty);
  let t = clamp(a, 0.0, 1.0);
  let paper = vec3f(0.988, 0.988, 0.984); let ink = vec3f(0.11, 0.11, 0.13);
  return vec4f(mix(paper, ink, t), 1.0);
}` });
  pipeline = device.createRenderPipeline({ layout: 'auto', vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [{ format }] }, primitive: { topology: 'triangle-list' } });
  bindGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: viewU } }, { binding: 1, resource: { buffer: solver.fine.phi } }] });

  resize();
  new ResizeObserver(resize).observe(stage);
  msg.style.display = 'none';
  $('hint').classList.remove('gone'); placeHint();
  $('toggle').disabled = false;
  requestAnimationFrame(loop);
  setInterval(readStats, 500);
}

function resize() {
  const r = stage.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
  for (const c of [gpuCanvas, overlay]) { c.width = Math.max(1, Math.round(r.width * dpr)); c.height = Math.max(1, Math.round(r.height * dpr)); }
  if (device) device.queue.writeBuffer(viewU, 0, new Float32Array([gpuCanvas.width, gpuCanvas.height, NX, NY]));
  drawOverlay();
  if (!$('hint').classList.contains('gone')) placeHint();
}

function adaptUpdates(dt, kUsed) {
  if (MANUAL_K !== null || !solver || kUsed !== solver.updates || dt > 200) return;
  if (adaptWarm > 0) { adaptWarm--; return; }
  gpuEma = gpuEma === null ? dt : 0.88 * gpuEma + 0.12 * dt;
  const k = solver.updates;
  if (blockedK < Infinity && gpuEma < blockedAtMs * 0.75) blockedK = Infinity;
  if (adaptCool > 0) {
    adaptCool--;
    if (dt > ADAPT.panicMs && k > ADAPT.minK && adaptCool <= 12) {
      blockedK = Math.min(blockedK, k);
      blockedAtMs = dt * (k - 1) / k;
      solver.updates = k - 1;
      gpuEma = blockedAtMs;
      adaptCool = 10;
      showStatus();
    }
    return;
  }
  if (gpuEma > ADAPT.dnMs && k > ADAPT.minK) {
    blockedK = Math.min(blockedK, k);
    blockedAtMs = gpuEma * (k - 1) / k;
    solver.updates = k - 1;
    gpuEma = blockedAtMs;
    adaptCool = 16;
    showStatus();
  } else if (gpuEma <= ADAPT.upMs && k + 1 < blockedK && k < ADAPT.maxK) {
    solver.updates = k + 1;
    gpuEma = null; // measure the new k cleanly without assuming c0 = 0
    adaptCool = 16;
    showStatus();
  }
}

function loop() {
  requestAnimationFrame(loop);
  if (!solver || inflight >= 2) return;
  const didRun = running, kUsed = solver.updates;
  const enc = device.createCommandEncoder();
  // On a load change: two extra state iterations so the accuracy gate reopens quickly, and a fresh step scale
  // (it has shrunk to ~0 once the design has settled), so the optimizer follows the load during a drag.
  if (pendingLoad) device.queue.writeBuffer(solver.fine.S, 126 * 4, new Float32Array([solver.fine.o.scaleMax]));
  const extra = pendingLoad ? [...solver.loadOps(load), ...solver.fine.stateOps(2)] : [];
  const isLoad = pendingLoad;
  pendingLoad = false;
  // a load-change frame trades one design update for the extra state iterations, so dragging keeps the frame rate
  if (didRun) { solver.updates = isLoad ? Math.max(1, kUsed - 1) : kUsed; solver.encodeFrame(enc, extra); solver.updates = kUsed; }
  else if (extra.length) solver.fine.encode(enc, [{ name: 'load', ops: extra }]);
  let target, doRb = false;
  if (READBACK) {
    const W = gpuCanvas.width, H = gpuCanvas.height;
    if (!rbTex || rbW !== W || rbH !== H) {
      rbW = W; rbH = H;
      rbTex = device.createTexture({ size: [W, H], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
      rbBuf = device.createBuffer({ size: Math.ceil(W * 4 / 256) * 256 * H, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    }
    target = rbTex.createView(); doRb = !rbBusy;
  } else target = ctx.getCurrentTexture().createView();
  const pass = enc.beginRenderPass({ colorAttachments: [{ view: target, loadOp: 'clear', storeOp: 'store', clearValue: { r: 1, g: 1, b: 1, a: 1 } }] });
  pass.setPipeline(pipeline); pass.setBindGroup(0, bindGroup); pass.draw(3); pass.end();
  const bpr = Math.ceil(rbW * 4 / 256) * 256;
  if (doRb) enc.copyTextureToBuffer({ texture: rbTex }, { buffer: rbBuf, bytesPerRow: bpr }, [rbW, rbH]);
  const tSubmit = performance.now();
  device.queue.submit([enc.finish()]);
  if (doRb) {
    rbBusy = true;
    const W = rbW, H = rbH, buf = rbBuf;
    buf.mapAsync(GPUMapMode.READ).then(() => {
      const src = new Uint8Array(buf.getMappedRange()), img = new ImageData(W, H);
      for (let y = 0; y < H; y++) img.data.set(src.subarray(y * bpr, y * bpr + W * 4), y * W * 4);
      buf.unmap(); ctx.putImageData(img, 0, 0); rbBusy = false;
    });
  }
  inflight++;
  device.queue.onSubmittedWorkDone().then(() => {
    inflight--;
    if (didRun) { frames++; if (!isLoad) adaptUpdates(performance.now() - tSubmit, kUsed); } // drag frames are not representative
  });
  const now = performance.now();
  if (now - fpsT0 > 500) { fps = frames * 1000 / (now - fpsT0); frames = 0; fpsT0 = now; showStatus(); }
}

// occasional non-blocking readback of the fine-level stats (volume fraction)
let statsBusy = false, statsBuf;
async function readStats() {
  if (statsBusy || !solver) return;
  statsBusy = true;
  statsBuf ||= device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(solver.fine.S, 133 * 4, statsBuf, 0, 4); // STATS + 5: sum of phi
  device.queue.submit([enc.finish()]);
  await statsBuf.mapAsync(GPUMapMode.READ);
  volFrac = new Float32Array(statsBuf.getMappedRange())[0] / (NX * NY);
  statsBuf.unmap();
  statsBusy = false;
  showStatus();
}
function showStatus() {
  $('status').textContent = running ? `${fps.toFixed(0)} frames/s · ${solver.updates} update${solver.updates > 1 ? "s" : ""}/frame` + (volFrac != null ? ` · ${(100 * volFrac).toFixed(1)}% material` : '') : 'paused';
}

// ---- overlay: clamped edge and the draggable load
function drawOverlay() {
  const g = overlay.getContext('2d'), W = overlay.width, H = overlay.height, s = W / 1000;
  g.clearRect(0, 0, W, H);
  // clamped left edge
  g.fillStyle = '#6250d6'; g.fillRect(0, 0, 4 * s, H);
  g.strokeStyle = '#6250d6'; g.lineWidth = 1.5 * s;
  for (let y = -10 * s; y < H; y += 14 * s) { g.beginPath(); g.moveTo(4 * s, y + 10 * s); g.lineTo(12 * s, y); g.stroke(); }
  // load segment with arrows (length ~ strength)
  const x0 = (load.cx - load.w / 2) * W, x1 = (load.cx + load.w / 2) * W, y = (1 - load.cy) * H;
  const len = (16 + 22 * Math.log2(1 + load.F)) * s;
  g.strokeStyle = '#e34948'; g.fillStyle = '#e34948'; g.lineWidth = 3 * s; g.lineCap = 'round';
  g.beginPath(); g.moveTo(x0, y - len); g.lineTo(x1, y - len); g.stroke();
  const n = Math.max(1, Math.round((x1 - x0) / (18 * s)));
  for (let i = 0; i <= n; i++) {
    const x = n ? x0 + (x1 - x0) * i / n : (x0 + x1) / 2;
    g.lineWidth = 2 * s; g.beginPath(); g.moveTo(x, y - len); g.lineTo(x, y - 6 * s); g.stroke();
    g.beginPath(); g.moveTo(x, y); g.lineTo(x - 4.5 * s, y - 8 * s); g.lineTo(x + 4.5 * s, y - 8 * s); g.closePath(); g.fill();
  }
}
// first-visit hint: a pulsing ring on the load and a "Drag the load" tag; gone after the first drag
function placeHint() {
  const h = $('hint'), r = stage.getBoundingClientRect(), s = r.width / 1000, len = (16 + 22 * Math.log2(1 + load.F)) * s;
  h.style.setProperty('--off', `${len / 2 + 16}px`);
  h.style.transform = `translate(${load.cx * r.width}px, ${(1 - load.cy) * r.height - len / 2}px)`;
}
function hideHint() { $('hint').classList.add('gone'); }
function setLoadFromEvent(e) {
  const r = overlay.getBoundingClientRect();
  load.cx = Math.min(1, Math.max(0.02, (e.clientX - r.left) / r.width));
  load.cy = Math.min(1, Math.max(0, 1 - (e.clientY - r.top) / r.height));
  pendingLoad = true; drawOverlay();
}
overlay.addEventListener('pointerdown', e => { hideHint(); overlay.setPointerCapture(e.pointerId); overlay.classList.add('dragging'); setLoadFromEvent(e); });
overlay.addEventListener('pointermove', e => { if (overlay.hasPointerCapture(e.pointerId)) setLoadFromEvent(e); });
overlay.addEventListener('pointerup', e => { overlay.releasePointerCapture(e.pointerId); overlay.classList.remove('dragging'); });

const widthIn = $('width'), strIn = $('strength');
function syncInputs() {
  load.w = +widthIn.value; load.F = 2 ** +strIn.value;
  $('widthOut').textContent = (100 * load.w).toFixed(0) + '%';
  $('strengthOut').textContent = load.F.toFixed(2) + '×';
  pendingLoad = true; drawOverlay();
}
function syncDetail(apply) {
  const g = gammaOf(+$('detail').value);
  $('detailOut').textContent = 'γ ' + (g >= 0.01 ? g.toFixed(2) : g >= 0.001 ? g.toFixed(3) : g.toFixed(4));
  if (apply && solver) { solver.fine.setParams({ gamma: g }); adaptWarm = 4; blockedK = Infinity; } // programs rebuild with the new weight
}
$('detail').addEventListener('input', () => syncDetail(false));
$('detail').addEventListener('change', () => syncDetail(true));
syncDetail(false);
widthIn.addEventListener('input', syncInputs); strIn.addEventListener('input', syncInputs);
$('toggle').addEventListener('click', () => {
  running = !running;
  $('toggle').textContent = running ? 'Pause' : 'Run';
  $('toggle').classList.toggle('paused', !running);
  showStatus();
});
syncInputs();
init().catch(e => { console.error(e); fail('Error: ' + e.message); });
