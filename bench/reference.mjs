// long from-scratch runs on the post-edit configuration, to get the converged reference optimum
import { getDevice } from '../test/node-gpu.js';
import { TopOpt2D } from '../src/topopt2d.js';
import { SCENARIOS } from './scenarios.js';
import fs from 'fs';
const { dev } = await getDevice();
const sc = SCENARIOS.jump;
const method = process.argv[2], iters = +process.argv[3];
const opts = { ...sc.opts, ...(method === 'mm' ? { stateSteps: 1 } : {}) };
const t = new TopOpt2D(dev, 256, 128, opts);
t.setScene(sc.scene(0)); await t.init(); // same Cref as the experiments
await t.changeScene(sc.scene(5));
t.setPhi(new Float32Array(t.N).fill(0.5)); await t.rebuild();
const t0 = performance.now(); let st;
for (let k = 0; k < iters; k++) st = method === 'mm' ? await t.stepMM() : await t.stepLBFGS();
const ms = performance.now() - t0;
const tr = await t.evalTrue(1e-7);
console.log(method, iters, 'iters', (ms / 1000).toFixed(1), 's', 'J(gpu truth)', tr.J.toFixed(5), 'C', tr.C.toFixed(4), 'vol', tr.volFrac.toFixed(3));
fs.mkdirSync('out/ref', { recursive: true });
fs.writeFileSync(`out/ref/${method}.f32`, Buffer.from((await t.readPhi()).buffer));
process.exit(0);
