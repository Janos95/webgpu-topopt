// node bench/experiment.mjs <scenario> <method> [nelx nely] [--truthAll t0,t1]
import { getDevice } from '../test/node-gpu.js';
import { TopOpt2D } from '../src/topopt2d.js';
import { SCENARIOS, METHODS } from './scenarios.js';
import fs from 'fs';

const [scName, mName] = process.argv.slice(2, 4);
const nelx = +(process.argv[4] || 256), nely = +(process.argv[5] || 128);
const ta = process.argv.indexOf('--truthAll');
const truthAll = ta > 0 ? process.argv[ta + 1].split(',').map(Number) : null;
const fps = 30, truthDt = +(process.env.GPU_TRUTH_DT || 0); // GPU truth off by default: exact fp64 truth is computed offline from frames
const fa = process.argv.indexOf('--framesAll');
const framesAll = fa > 0 ? process.argv[fa + 1].split(',').map(Number) : null;
const sc = SCENARIOS[scName], me = METHODS[mName];
const { dev, info } = await getDevice();
const t = new TopOpt2D(dev, nelx, nely, { ...sc.opts, ...me.opts });
let scene = sc.scene(0);
t.setScene(scene);
await t.init();
const outDir = `out/exp/${scName}_${nelx}x${nely}`;
fs.mkdirSync(outDir, { recursive: true });
let sceneIdx = 0;
async function dumpScene() { // load vector and free mask for the offline fp64 truth
  const nd = t.levels[0].ndof;
  fs.writeFileSync(`${outDir}/${mName}.scene${sceneIdx}.f32`, Buffer.concat([Buffer.from((await t.readBuffer(t.f, nd * 4)).buffer), Buffer.from((await t.readBuffer(t.FR, nd * 4)).buffer)]));
}
await dumpScene();
const frameFile = fs.openSync(`${outDir}/${mName}.frames.f32`, 'w');
const log = { scenario: scName, method: mName, nelx, nely, gpu: info.description || info.device, Cref: t.Cref, opts: t.o, iters: [], truth: [], frames: [], scenes: [] };
log.scenes.push({ t: 0, scene });

let vt = 0, k = 0, nextFrame = 0, nextTruth = 0;
const step = { mm: () => t.stepMM(), lbfgs: () => t.stepLBFGS(), lbfgs1: () => t.stepLBFGS1() }[me.step];
const wall0 = performance.now();
while (vt < sc.duration) {
  // untimed: frames, truth, scene changes
  const inFA = framesAll && vt >= framesAll[0] && vt <= framesAll[1];
  if (vt >= nextFrame || inFA) {
    const phi = await t.readPhi();
    fs.writeSync(frameFile, Buffer.from(phi.buffer));
    log.frames.push({ t: +vt.toFixed(5), k, scene: sceneIdx, video: vt >= nextFrame });
    while (nextFrame <= vt) nextFrame += 1 / fps;
  }
  const inAll = truthAll && vt >= truthAll[0] && vt <= truthAll[1];
  if ((truthDt > 0 && vt >= nextTruth) || inAll) {
    const tr = await t.evalTrue();
    log.truth.push({ t: +vt.toFixed(5), k, J: tr.J, C: tr.C, vol: tr.volFrac, per: tr.per });
    while (nextTruth <= vt) nextTruth += truthDt;
  }
  const sNew = sc.scene(vt);
  if (sNew.key !== scene.key) {
    scene = sNew;
    const c0 = performance.now();
    await t.changeScene(scene);
    vt += (performance.now() - c0) / 1000; // the edit itself costs time
    sceneIdx++; await dumpScene();
    log.scenes.push({ t: vt, scene });
  }
  const s0 = performance.now();
  const st = await step();
  const dt = (performance.now() - s0) / 1000;
  vt += dt;
  log.iters.push({ t: +vt.toFixed(5), dt: +(dt * 1000).toFixed(3), J: st.J, res: st.res, ch: st.choice, its: st.its, solves: st.solves, acc: st.accepted });
  k++;
}
fs.closeSync(frameFile);
log.wallSeconds = (performance.now() - wall0) / 1000;
fs.writeFileSync(`${outDir}/${mName}.json`, JSON.stringify(log));
const dts = log.iters.map(i => i.dt).sort((a, b) => a - b);
console.log(`${scName} ${mName}: ${k} iterations in ${sc.duration}s virtual, median ${dts[dts.length >> 1]} ms/iter, final Jest ${log.iters.at(-1).J?.toFixed(4)}, wall ${log.wallSeconds.toFixed(1)}s`);
process.exit(0);
