// long run from a uniform start: single fine level vs cascade; accurate objective sampled every few seconds
// node bench/ml_long.mjs 2048x1024 single|cascade seconds
import { getDevice } from '../test/node-gpu.js';
import { TopOpt2D } from '../src/topopt2d.js';
import { Cascade } from '../src/multilevel.js';
import fs from 'fs';
const { dev } = await getDevice();
const [nx, ny] = process.argv[2].split('x').map(Number);
const mode = process.argv[3], T = +process.argv[4];
const scene = { loads: [], supports: [{ rect: [0, 0, 0, 1], fix: 'xy' }] }, load = { cx: 0.92, cy: 0.5, w: 0.06, F: 1 };
const opts = { volPenalty: 3, rebuildEvery: 4 };
let fine, step;
if (mode === 'cascade') {
  const c = new Cascade(dev, nx, ny, { factor: 8, coarseUpdates: 4, opts }); await c.init(scene, load);
  fine = c.fine; step = () => c.step({ read: false });
} else {
  fine = new TopOpt2D(dev, nx, ny, { ...opts, stateSteps: 1 });
  fine.setScene(scene); await fine.submit([{ name: 'l', ops: [fine.setSegmentLoad(load)] }], { read: false }); await fine.init();
  step = () => fine.stepMM({ read: false });
}
const out = []; let vt = 0, k = 0, next = 0;
const sample = async () => { const tr = await fine.evalTrue(1e-6); out.push({ t: +vt.toFixed(2), k, J: tr.J, C: tr.C, vol: tr.volFrac }); };
while (vt < T) {
  if (vt >= next) { await sample(); next += vt < 10 ? 1 : 5; }
  const s = performance.now(); await step(); await dev.queue.onSubmittedWorkDone(); vt += (performance.now() - s) / 1000; k++;
}
await sample();
console.log(mode, JSON.stringify(out.filter((_, i) => i % 2 === 0 || i === out.length - 1).map(x => [x.t, +x.J.toFixed(4), +x.vol.toFixed(3)])));
fs.mkdirSync('out/long', { recursive: true });
fs.writeFileSync(`out/long/${nx}x${ny}_${mode}.json`, JSON.stringify(out));
fs.writeFileSync(`out/long/${nx}x${ny}_${mode}.f32`, Buffer.from((await fine.readPhi()).buffer));
process.exit(0);
