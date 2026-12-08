// headless Chromium check of the demo page: WebGPU init, frames running, drag the load, screenshots
import { chromium } from 'playwright';
const url = process.argv[2] || 'http://127.0.0.1:8765/?readback=1';
const browser = await chromium.launch({ channel: process.env.CH || undefined, headless: true,
  args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist'] }); // use ?readback=1 (no GPU swap chain headless)
const page = await browser.newPage({ viewport: { width: 1280, height: 860 } });
page.on('console', m => console.log('[console]', m.type(), m.text()));
page.on('pageerror', e => console.log('[pageerror]', e.message));
await page.goto(url);
const has = await page.evaluate(async () => { const a = await navigator.gpu?.requestAdapter(); return a ? (a.info?.description || a.info?.vendor || 'adapter') : 'none'; });
console.log('adapter:', has);
await page.waitForFunction(() => document.getElementById('msg').style.display === 'none', null, { timeout: 120000 }).catch(e => console.log('init timeout'));
console.log('msg:', await page.textContent('#msg'));
await page.waitForTimeout(+(process.env.WAIT || 6000));
console.log('status:', await page.textContent('#status'));
await page.screenshot({ path: 'out/browser_1.png' });
const box = await page.locator('#overlay').boundingBox();
await page.mouse.move(box.x + box.width * 0.92, box.y + box.height * 0.5);
await page.mouse.down();
for (let i = 0; i <= 40; i++) { await page.mouse.move(box.x + box.width * (0.92 - 0.3 * i / 40), box.y + box.height * (0.5 + 0.35 * i / 40)); await page.waitForTimeout(50); }
await page.mouse.up();
await page.waitForTimeout(4000);
console.log('status:', await page.textContent('#status'));
await page.screenshot({ path: 'out/browser_2.png' });
// detail slider: switch to a coarse perimeter weight and back
await page.evaluate(() => { const d = document.getElementById('detail'); d.value = '0.4'; d.dispatchEvent(new Event('input')); d.dispatchEvent(new Event('change')); });
await page.waitForTimeout(5000);
console.log('detail:', await page.textContent('#detailOut'), 'status:', await page.textContent('#status'));
await page.screenshot({ path: 'out/browser_3.png' });
await browser.close();
