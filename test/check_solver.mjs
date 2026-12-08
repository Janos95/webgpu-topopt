// correctness check: GPU tight solve vs scipy direct solve on a small grid
import { getDevice } from './node-gpu.js';
import { TopOpt2D, computeK0 } from '../src/topopt2d.js';
import fs from 'fs';
const { dev } = await getDevice();
const nelx = +(process.argv[2] || 32), nely = +(process.argv[3] || 16);
const t = new TopOpt2D(dev, nelx, nely, {});
const scene = { loads: [{ x: 1, y: 0.5, fx: 0, fy: -1, r: 0.05 }], supports: [{ x: 0, y: 0.5, r: 0.6, fix: 'xy' }] };
t.setScene(scene);
// random-ish design with contrast
const phi = new Float32Array(t.N);
const kind = process.argv[5] || 'holes';
for (let i = 0; i < t.N; i++) {
  const ex = i % nelx, ey = Math.floor(i / nelx);
  if (kind === 'uniform') phi[i] = 0.5;
  else if (kind === 'islands') phi[i] = (Math.sin(ex * 0.4) * Math.cos(ey * 0.5) > 0) ? 1 : 0.02;
  else { const cx = (ex + 0.5) / nely, cy = (ey + 0.5) / nely; const hx = cx * 4 % 1 - 0.5, hy = cy * 4 % 1 - 0.5; phi[i] = (hx * hx + hy * hy < 0.12) ? 0 : 1; }
}
t.setPhi(phi);
await t.rebuild();
let it = 0; const nrs = +(process.argv[4] || 1); for (let k = 0; k < nrs; k++) { it += await t.tightSolve(1e-6, 500); console.log('restart', k, 'rel(recursive)', t.lastSolve.rel); }
console.log('levels', t.levels.map(l => `${l.nex}x${l.ney}`).join(' '), 'PCG its', it, 'rel', t.lastSolve.rel);
await t.submit([{ name: 'r', ops: [t.opMat(0, 'resid', t.v, t.q, t.f)] }], { read: false });
const rg = await t.readBuffer(t.q, t.levels[0].ndof * 4);
const u = await t.readState();
const E = await t.readBuffer(t.E, t.N * 4);
const f = await t.readBuffer(t.f, t.levels[0].ndof * 4);
const fr = await t.readBuffer(t.FR, t.levels[0].ndof * 4);
fs.mkdirSync('out', { recursive: true });
fs.writeFileSync('out/check.json', JSON.stringify({ nelx, nely, K0: Array.from(computeK0(0.3)), E: Array.from(E), f: Array.from(f), fr: Array.from(fr), u: Array.from(u), rg: Array.from(rg) }));
process.exit(0);
