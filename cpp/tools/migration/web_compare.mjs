// Headless-Chromium comparison of the C++ page (3d.html + cpp/web/, Emscripten) against the retired JS page (3d.html +
// demo/main3d.js of JS_COMMIT), both through ?readback=1 (headless Chrome here cannot present a WebGPU canvas).
// The harness owns requestAnimationFrame and steps a frame only when the GPU is idle, so both pages run exactly the
// same frames: with ?k=1 every frame is one update + one render. The same script runs on both pages: U frames, then a
// drag with real mouse events (the load gizmo; on the footbridge a spline handle and the clearance-box handle), one
// frame per mouse move, then more frames. At every checkpoint the update count, the objective and the canvas pixels
// must agree.
// usage: node web_compare.mjs [n=64|default] [U=60] [scene=base|corners|deck|footbridge]
//   n=default: no ?n= parameter (the page's default grid, 512x256x256)
import http from 'http';
import fs from 'fs';
import path from 'path';
import { chromium } from 'playwright';
import { ROOT, OUT, JS_ROOT as JS_PAGE } from './jsref.mjs';
const nArg = process.argv[2] || '64', U = +(process.argv[3] || 60), scene = process.argv[4] || 'base';
const SITE = process.env.TOPOPT_SITE ? path.resolve(process.env.TOPOPT_SITE) + '/' : ROOT; // the directory with the C++ page's 3d.html
const ONLY = process.env.ONLY; // 'cpp': run the script on the C++ page alone
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.css': 'text/css' };
const server = http.createServer((req, res) => {
  const u = new URL(req.url, 'http://x');
  const file = u.pathname.startsWith('/cpp/') ? SITE + u.pathname.slice(5) : JS_PAGE + u.pathname.slice(u.pathname.startsWith('/js/') ? 4 : 1);
  if (!fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.writeHead(404); return res.end(); }
  res.writeHead(200, { 'content-type': TYPES[path.extname(file)] || 'application/octet-stream' });
  fs.createReadStream(file).pipe(res);
});
await new Promise(r => server.listen(0, '127.0.0.1', r));
const port = server.address().port;
const browser = await chromium.launch({ headless: true, args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist'] });
fs.mkdirSync(OUT + 'web', { recursive: true });
const tag = `${scene}_${nArg}`;

async function open(kind, query) {
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: 1 });
  const log = [];
  page.on('console', m => { if (m.type() === 'error' || m.type() === 'warning' || process.env.VERBOSE) log.push(`[${m.type()}] ${m.text()}`); });
  page.on('pageerror', e => log.push('[pageerror] ' + e.message));
  // frames only when the harness says so; free-running until the scene is set up (the message overlay disappears)
  await page.addInitScript(() => {
    let q = [];
    const native = window.requestAnimationFrame.bind(window);
    window.requestAnimationFrame = cb => { q.push(cb); return 0; };
    window.__step = () => { const c = q; q = []; for (const cb of c) cb(performance.now()); };
    window.__auto = true;
    // GPU work in flight (both pages skip a frame while two frames are still in flight): the harness steps only when idle
    window.__pending = 0;
    const track = (proto, name) => { const orig = proto[name]; proto[name] = function (...a) { window.__pending++; const p = orig.apply(this, a); p.finally(() => { window.__pending--; }).catch(() => {}); return p; }; };
    if (window.GPUQueue) { track(GPUQueue.prototype, 'onSubmittedWorkDone'); track(GPUBuffer.prototype, 'mapAsync'); }
    window.__idle = () => new Promise(r => { const c = () => window.__pending === 0 ? setTimeout(r, 4) : setTimeout(c, 2); c(); });
    // the browser keeps producing frames (WebGPU promises need them); the page's callbacks only run in auto mode
    const tick = () => { native(tick); const m = document.getElementById('msg'); if (window.__auto && m && m.style.display === 'none') window.__auto = false; if (window.__auto) window.__step(); };
    native(tick);
  });
  await page.goto(`http://127.0.0.1:${port}/${kind}/3d.html?${query}`);
  await page.waitForFunction(() => window.__auto === false, null, { timeout: +(process.env.INIT_TIMEOUT || 240000), polling: 100 }).catch(async () => {
    console.log(`${kind} page did not become ready: msg "${await page.textContent('#msg')}"; console: ${log.join(' | ').slice(0, 800)}`);
    throw new Error('init timeout');
  });
  return { page, log };
}
const frames = (page, count) => page.evaluate(async count => { for (let i = 0; i < count; i++) { await window.__idle(); window.__step(); } await window.__idle(); }, count);
async function checkpoint(page, label, list) {
  await page.waitForTimeout(1300); // the status (window.__demo) refreshes every 0.5 s
  const d = await page.evaluate(() => window.__demo);
  const px = await page.evaluate(() => document.getElementById('gpu').toDataURL('image/png'));
  list.push({ label, updates: d.updates, J: d.stats?.J, vol: d.stats?.volFrac, px });
}
// drag from (x, y) by (dx, dy) in `steps` mouse moves, one frame after each
async function dragBy(page, x, y, dx, dy, steps) {
  const box = await page.locator('#overlay').boundingBox();
  await page.mouse.move(box.x + x, box.y + y); await page.mouse.down();
  for (let i = 1; i <= steps; i++) { await page.mouse.move(box.x + x + dx * i / steps, box.y + y + dy * i / steps); await frames(page, 1); }
  await page.mouse.up();
}
async function script(kind) {
  const t0 = Date.now(), cps = [], notes = [];
  // the C++ page runs the plain solver here (no sparse updates, no coarse start): that is what the JS page was
  const { page, log } = await open(kind, `readback=1${nArg === 'default' ? '' : `&n=${nArg}`}&k=1&scene=${scene}&sparse=0&coarse=0`);
  const tInit = (Date.now() - t0) / 1000;
  await frames(page, U);
  await checkpoint(page, `after ${U} frames`, cps);
  if (scene === 'footbridge') {
    const f0 = await page.evaluate(() => window.__footbridge());
    const h = f0.handles.find(h => h.index === 1);
    await dragBy(page, h.screen[0], h.screen[1], -30, 60, 8); // a spline handle
    await frames(page, 6);
    const f1 = await page.evaluate(() => window.__footbridge());
    notes.push(`handle 1 moved from z ${f0.points[1][2].toFixed(3)} to ${f1.points[1][2].toFixed(3)}`);
    await checkpoint(page, 'after the spline drag', cps);
    await dragBy(page, f1.boxScreen[0], f1.boxScreen[1], 150, -75, 8); // the clearance box, towards the bridge
    await frames(page, 6);
    const f2 = await page.evaluate(() => window.__footbridge());
    notes.push(`box moved from cz ${f1.clearBox.cz.toFixed(3)} to ${f2.clearBox.cz.toFixed(3)}; ${f2.loadArrows} load arrows`);
    await checkpoint(page, 'after the box drag', cps);
  } else {
    const g = await page.evaluate(() => window.__gizmo());
    const tip = g.tips.y, c = g.c;
    const l0 = await page.evaluate(() => ({ ...window.__demo.load }));
    await dragBy(page, c[0] + 0.7 * (tip[0] - c[0]), c[1] + 0.7 * (tip[1] - c[1]), 0, scene === 'deck' ? 120 : 50, 8); // the load, by its y handle
    await frames(page, 6);
    const l1 = await page.evaluate(() => ({ ...window.__demo.load }));
    notes.push(`load moved from cy ${l0.cy} to ${l1.cy.toFixed(3)}`);
    await checkpoint(page, 'after the load drag', cps);
  }
  await page.screenshot({ path: `${OUT}web/${kind}_${tag}.png` });
  await page.close();
  return { cps, notes, log, tInit };
}
const res = {};
for (const kind of ONLY ? [ONLY] : ['js', 'cpp']) {
  res[kind] = await script(kind);
  const r = res[kind];
  console.log(`${kind} page (${tag}): ready after ${r.tInit.toFixed(1)} s; ${r.cps.map(c => `${c.label}: update ${c.updates}, J ${c.J?.toFixed(6)}, material ${(100 * c.vol).toFixed(3)}%`).join('; ')}; ${r.notes.join('; ')}${r.log.length ? '; console: ' + r.log.slice(0, 2).join(' | ').slice(0, 300) : ''}`);
}
let ok = true;
if (!ONLY) {
  const a = res.js.cps, b = res.cpp.cps;
  for (let i = 0; i < a.length; i++) {
    const same = a[i].updates === b[i].updates && a[i].J === b[i].J && a[i].px === b[i].px;
    ok = ok && same;
    console.log(`  ${a[i].label}: updates ${a[i].updates} vs ${b[i].updates}; J ${a[i].J === b[i].J ? 'identical' : `differs (${a[i].J} vs ${b[i].J})`}; canvas pixels ${a[i].px === b[i].px ? 'identical' : 'DIFFER'}`);
  }
  console.log(`${tag}: ${ok ? 'the C++ page matches the JS page at every checkpoint' : 'MISMATCH'}`);
}
await browser.close(); server.close();
process.exit(ok ? 0 : 1);
