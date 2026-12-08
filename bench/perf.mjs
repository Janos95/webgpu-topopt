// Per-update cost vs grid size: synced latency, pipelined throughput, GPU phase breakdown, solver kernels
import { getDevice } from '../test/node-gpu.js';
import { TopOpt2D } from '../src/topopt2d.js';
import { SCENARIOS } from './scenarios.js';
import fs from 'fs';
const { dev, info } = await getDevice();
const sizes = (process.argv[2] || '128x64,256x128,512x256,1024x512,2048x1024').split(',').map(s => s.split('x').map(Number));
const smoother = process.argv[3] || 'gs';
const med = a => { const b = [...a].sort((x, y) => x - y); return b[b.length >> 1]; };
const results = [];
for (const [nx, ny] of sizes) {
  const sc = SCENARIOS.jump;
  const t = new TopOpt2D(dev, nx, ny, { ...sc.opts, stateSteps: 1, smoother });
  t.setScene(sc.scene(0)); await t.init();
  const warm = 400;
  for (let k = 0; k < warm; k++) await t.stepMM();
  // synced latency (one readback per update)
  const lat = [];
  for (let k = 0; k < 60; k++) { const s = performance.now(); await t.stepMM(); lat.push(performance.now() - s); }
  // pipelined throughput (no readback; the GPU-side gate needs none)
  const n = 100, s0 = performance.now();
  for (let k = 0; k < n; k++) await t.stepMM({ read: false });
  await dev.queue.onSubmittedWorkDone();
  const thr = (performance.now() - s0) / n;
  // GPU timestamps per phase
  t.enableTiming();
  const ph = {};
  for (let k = 0; k < 20; k++) { const st = await t.stepMM(); for (const [a, b] of Object.entries(st.times)) (ph[a] ||= []).push(b); }
  // kernel micro-benchmarks
  const nd = t.levels[0].ndof;
  const vc = []; t.vcycleOps(vc, t.r, t.z);
  const mv = [t.opMat(0, 'matvec', t.p, t.q)];
  const rep = (ops, r) => Array.from({ length: r }, () => ops).flat();
  const timeOps = async (ops, reps) => { const r = await t.submit([{ name: 'x', ops: rep(ops, reps) }]); return r.times.x / reps; };
  const medOf = async (ops, reps) => { const a = []; for (let i = 0; i < 5; i++) a.push(await timeOps(ops, reps)); return med(a); };
  const vcy = await medOf(vc, 10), mvt = await medOf(mv, 50), hie = await medOf(t.hierarchyOps(), 5);
  t.timing = false;
  // tight solve from zero and warm-started on the optimized design
  dev.queue.writeBuffer(t.v, 0, new Float32Array(nd));
  const ts0 = performance.now(); const itsCold = await t.tightSolve(1e-5, 2000); const msCold = performance.now() - ts0;
  const res = {
    size: `${nx}x${ny}`, elements: nx * ny, dofs: nd, levels: t.levels.length, smoother,
    latency_ms: med(lat), throughput_ms: thr,
    gpu_phase_ms: Object.fromEntries(Object.entries(ph).map(([a, b]) => [a, med(b)])),
    vcycle_ms: vcy, matvec_ms: mvt, hierarchy_ms: hie,
    tight_cold: { its: itsCold, ms: msCold },
  };
  res.gpu_total_ms = Object.values(res.gpu_phase_ms).reduce((a, b) => a + b, 0);
  console.log(JSON.stringify(res));
  results.push(res);
}
fs.mkdirSync('out/perf', { recursive: true });
fs.writeFileSync(`out/perf/perf_${smoother}.json`, JSON.stringify({ gpu: info.description, results }, null, 1));
process.exit(0);
