// load-segment jump on a 2:1 cantilever: single-level MM vs two-level (MG/OPT) MM, wall-clock settling
// node bench/ml_recovery.mjs 2048x1024 single|two tPre tPost [coarseUpdates] [factor]
import { getDevice } from '../test/node-gpu.js';
import { TopOpt2D } from '../src/topopt2d.js';
import { TwoLevel, Cascade } from '../src/multilevel.js';
import fs from 'fs';
const { dev } = await getDevice();
const [nx, ny] = process.argv[2].split('x').map(Number);
const mode = process.argv[3], tPre = +process.argv[4], tPost = +process.argv[5];
const nc = +(process.argv[6] || 4), factor = +(process.argv[7] || 8);
const scene = { loads: [], supports: [{ rect: [0, 0, 0, 1], fix: 'xy' }] };
const loadA = { cx: 0.97, cy: 0.5, w: 0.06, F: 1 }, loadB = { cx: 0.6, cy: 0.1, w: 0.06, F: 1 };
const opts = { volPenalty: 3, rebuildEvery: 4, ...JSON.parse(process.env.OPTS || '{}') };
let solver, stepFn, loadFn, fine;
if (mode === 'two' || mode === 'cascade') {
  solver = new (mode === 'cascade' ? Cascade : TwoLevel)(dev, nx, ny, { factor, coarseUpdates: nc, opts });
  await solver.init(scene, loadA); fine = solver.fine;
  stepFn = () => solver.step(); loadFn = async l => { await fine.submit([{ name: 'l', ops: solver.loadOps(l) }], { read: false }); };
} else {
  fine = new TopOpt2D(dev, nx, ny, { ...opts, stateSteps: 1 });
  fine.setScene(scene); await fine.submit([{ name: 'l', ops: [fine.setSegmentLoad(loadA)] }], { read: false }); await fine.init();
  stepFn = () => fine.stepMM(); loadFn = async l => { await fine.submit([{ name: 'l', ops: [fine.setSegmentLoad(l)] }], { read: false }); };
}
const log = []; let vt = 0, k = 0;
const run = async (until, phase) => { while (vt < until) { const s = performance.now(); const st = await stepFn(); vt += (performance.now() - s) / 1000; k++; if (k % 5 === 0) log.push({ t: vt, k, J: st.J, res: st.res, vol: st.volFrac, phase, acc: st.coarseAccept }); } };
await run(tPre, 'pre');
const pre = log.at(-1);
fs.mkdirSync('out/ml', { recursive: true });
fs.writeFileSync(`out/ml/${nx}x${ny}_${mode}_pre.f32`, Buffer.from((await fine.readPhi()).buffer));
await loadFn(loadB); const tEdit = vt;
await run(tPre + tPost, 'post');
const post = log.filter(x => x.phase === 'post'), Jend = post.at(-1).J;
const within = tol => { const x = post.find(x => x.J <= Jend * (1 + tol) && x.res < 0.02); return x ? +(x.t - tEdit).toFixed(2) : null; };
console.log(JSON.stringify({ size: `${nx}x${ny}`, mode, nc, factor, ms_per_frame: +(vt * 1000 / k).toFixed(2), J_pre: +pre.J.toFixed(4), vol_pre: +pre.vol.toFixed(3), J_end: +Jend.toFixed(4), vol_end: +post.at(-1).vol.toFixed(3), settle_10pct_s: within(0.1), settle_2pct_s: within(0.02),
  J_at: [0.25, 0.5, 1, 2, 4, 8].filter(d => d <= tPost).map(d => [d, +(post.find(x => x.t - tEdit >= d)?.J ?? NaN).toFixed(3)]) }));
fs.writeFileSync(`out/ml/${nx}x${ny}_${mode}.json`, JSON.stringify(log));
fs.writeFileSync(`out/ml/${nx}x${ny}_${mode}_post.f32`, Buffer.from((await fine.readPhi()).buffer));
process.exit(0);
