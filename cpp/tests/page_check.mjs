// Smoke test of the web page (3d.html -> cpp/web/) in headless Chromium, through ?readback=1 (headless Chrome cannot
// present a WebGPU canvas here): every scene starts and advances, the scene selector switches (also between the
// footbridge and the other scenes, which use different solvers), dragging the load gizmo / a spline handle / the
// clearance box changes the scene, and nothing is reported on the console.
//   node cpp/tests/page_check.mjs [n=64] [outdir for screenshots] [extra URL parameters]     needs playwright (npm install)
import http from 'http';
import fs from 'fs';
import path from 'path';
import { chromium } from 'playwright';
const ROOT = new URL('../../', import.meta.url).pathname;
const n = process.argv[2] || '64', shots = process.argv[3] || null;
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm' };
const server = http.createServer((req, res) => {
  const file = path.join(ROOT, new URL(req.url, 'http://x').pathname);
  if (!file.startsWith(ROOT) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.writeHead(404); return res.end(); }
  res.writeHead(200, { 'content-type': TYPES[path.extname(file)] || 'application/octet-stream' });
  fs.createReadStream(file).pipe(res);
});
await new Promise(r => server.listen(0, '127.0.0.1', r));
const browser = await chromium.launch({ headless: true, args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
const problems = [], log = [];
page.on('console', m => { if (m.type() === 'error' || m.type() === 'warning') log.push(m.text()); });
page.on('pageerror', e => log.push('pageerror: ' + e.message));
const demo = () => page.evaluate(() => window.__demo);
const settled = async (key, minUpdates) => {
  await page.waitForFunction(([k, u]) => window.__demo && window.__demo.sceneKey === k && !window.__demo.busy && window.__demo.updates >= u && window.__demo.stats, [key, minUpdates], { timeout: 240000, polling: 200 });
  return demo();
};
const dragBy = async (x, y, dx, dy) => {
  const box = await page.locator('#overlay').boundingBox();
  await page.mouse.move(box.x + x, box.y + y); await page.mouse.down();
  for (let i = 1; i <= 10; i++) { await page.mouse.move(box.x + x + dx * i / 10, box.y + y + dy * i / 10); await page.waitForTimeout(40); }
  await page.mouse.up();
};
// extra URL parameters as a third argument, e.g. "sparse=0&coarse=0"
const extra = process.argv[4] ? '&' + process.argv[4] : '';
await page.goto(`http://127.0.0.1:${server.address().port}/3d.html?readback=1&n=${n}${extra}`);
for (const key of ['base', 'footbridge', 'deck', 'corners', 'footbridge']) {
  if (key !== 'base') await page.selectOption('#scene', key);
  await page.waitForTimeout(600);
  const d0 = await settled(key, 40);
  if (key === 'footbridge') {
    const f0 = await page.evaluate(() => window.__footbridge());
    const h = f0.handles.find(h => h.index === 3);
    await dragBy(h.screen[0], h.screen[1], 20, -50);
    const f1 = await page.evaluate(() => window.__footbridge());
    await dragBy(f1.boxScreen[0], f1.boxScreen[1], 150, -75);
    const f2 = await page.evaluate(() => window.__footbridge());
    if (f1.points[3][2] === f0.points[3][2]) problems.push('footbridge: the spline handle did not move');
    if (f2.clearBox.cz === f1.clearBox.cz) problems.push('footbridge: the clearance box did not move');
    if (!f2.loadArrows) problems.push('footbridge: no load arrows');
  } else {
    const g = await page.evaluate(() => window.__gizmo());
    await dragBy(g.c[0] + 0.7 * (g.tips.y[0] - g.c[0]), g.c[1] + 0.7 * (g.tips.y[1] - g.c[1]), 0, 60);
    const d1 = await demo();
    if (d1.load.cy === d0.load.cy) problems.push(`${key}: the load did not move`);
  }
  await page.waitForTimeout(2500);
  const d = await demo();
  if (!(d.updates > d0.updates)) problems.push(`${key}: no updates after the drag`);
  if (!(d.stats && d.stats.volFrac > 0.005 && d.stats.volFrac < 0.6 && isFinite(d.stats.J))) problems.push(`${key}: implausible statistics ${JSON.stringify(d.stats)}`);
  console.log(`${key}: update ${d.updates}, J ${d.stats?.J?.toFixed(4)}, ${(100 * d.stats?.volFrac).toFixed(2)}% material, ${d.fps.toFixed(0)} frames/s, ${d.updRate.toFixed(0)} updates/s (headless, readback path)`);
  if (shots) { fs.mkdirSync(shots, { recursive: true }); await page.screenshot({ path: `${shots}/page_${n}_${key}.png` }); }
}
for (const l of log) problems.push('console: ' + l.slice(0, 300));
await browser.close(); server.close();
console.log(problems.length ? problems.join('\n') : 'page check passed');
process.exit(problems.length ? 1 : 0);
