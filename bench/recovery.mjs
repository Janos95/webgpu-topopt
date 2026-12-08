// How long does an edit take to settle at higher resolution? (jump scenario, mm-1cycle, GPU estimate of J)
import { getDevice } from '../test/node-gpu.js';
import { TopOpt2D } from '../src/topopt2d.js';
import { SCENARIOS } from './scenarios.js';
import fs from 'fs';
const { dev } = await getDevice();
const [nx, ny] = process.argv[2].split('x').map(Number);
const tPre = +process.argv[3], tPost = +process.argv[4];
const sc = SCENARIOS.jump;
const t = new TopOpt2D(dev, nx, ny, { ...sc.opts, stateSteps: 1 });
t.setScene(sc.scene(0)); await t.init();
const log = [];
let vt = 0, k = 0;
const run = async (until, phase) => {
  while (vt < until) {
    const s = performance.now(); const st = await t.stepMM(); vt += (performance.now() - s) / 1000; k++;
    if (k % 10 === 0) log.push({ t: +vt.toFixed(3), k, J: st.J, res: st.res, phase, moved: st.choice.some(c => c >= 0) });
  }
};
await run(tPre, 'pre');
const Jpre = log.at(-1).J;
const s = performance.now(); await t.changeScene(sc.scene(5)); vt += (performance.now() - s) / 1000;
const tEdit = vt;
await run(tPre + tPost, 'post');
const post = log.filter(x => x.phase === 'post');
const Jend = post.at(-1).J;
const within = tol => { const x = post.find(x => x.J <= Jend * (1 + tol) && x.res < 0.02); return x ? +(x.t - tEdit).toFixed(2) : null; };
const ms = vt * 1000 / k;
const out = { size: `${nx}x${ny}`, ms_per_update: +ms.toFixed(2), J_before_edit: Jpre, J_end: Jend, settle_10pct_s: within(0.10), settle_1pct_s: within(0.01),
  J_at: [0.5, 1, 2, 4, 8, 16].filter(d => d <= tPost).map(d => [d, +(post.find(x => x.t - tEdit >= d)?.J ?? NaN).toFixed(4)]) };
console.log(JSON.stringify(out));
fs.mkdirSync('out/recovery', { recursive: true });
fs.writeFileSync(`out/recovery/${nx}x${ny}.json`, JSON.stringify({ ...out, log }));
const phi = await t.readPhi(); fs.writeFileSync(`out/recovery/${nx}x${ny}.f32`, Buffer.from(phi.buffer));
process.exit(0);
