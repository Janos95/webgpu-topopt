// GPU time per update, C++ (topopt_solver_check) vs the retired JS solver (src/topopt3d_fast.js), same session, same method:
// timestamp queries around blocks of updates, minimum and median over the blocks.
// usage: node solver_time.mjs [n=256] [scene=base]
import fs from 'fs';
import { getDevice, tool, OUT, BUILD, JS_ROOT } from './common.mjs';
const { TopOpt3DFast } = await import(JS_ROOT + 'src/topopt3d_fast.js');
const corners4 = f => [[0, 0], [0, 1], [1, 0], [1, 1]].map(([a, b]) => ({ rect: f(a, b) }));
const SCENES = { base: { supports: [{ rect: [0, 0, 0, 0, 1, 1] }], load: { cx: 0.92, cy: 0.5, cz: 0.5, w: 0.06, F: 1 }, gamma: 0.35 },
  deck: { supports: corners4((a, b) => [a ? 0.95 : 0, 0, b ? 0.9 : 0, a ? 1 : 0.05, 0, b ? 1 : 0.1]), load: { cx: 0.5, cy: 1, cz: 0.5, w: 0.96, wz: 0.96, F: 1 }, gamma: 0.14, loadPad: 2 } };
const n = +(process.argv[2] || 256), scene = process.argv[3] || 'base', sc = SCENES[scene], dims = [2 * n, n, n];
const PER = 5, BLOCKS = 10, MARKS = [10, 100, 250];
const cmds = [`param gamma ${sc.gamma}`, `param loadPad ${sc.loadPad || 0}`, ...sc.supports.map(sp => `support ${sp.rect.join(' ')}`),
  `load ${sc.load.cx} ${sc.load.cy} ${sc.load.cz} ${sc.load.w} ${sc.load.wz ?? -1} ${sc.load.F}`, 'init'];
let at = 0;
for (const m of MARKS) { cmds.push(`steps ${m - at}`, `time ${PER} ${BLOCKS}`); at = m + PER * BLOCKS; }
const dir = `${OUT}time/${dims.join('x')}_${scene}`;
fs.mkdirSync(dir, { recursive: true });
fs.writeFileSync(`${dir}/case.txt`, [`grid ${dims.join(' ')}`, ...cmds].join('\n') + '\n');
const cpp = tool('topopt_solver_check', [`${dir}/case.txt`, dir], { quiet: true }).trim().split('\n').filter(l => l.startsWith('time'));

const { dev } = await getDevice();
const s = new TopOpt3DFast(dev, ...dims, { gamma: sc.gamma, loadPad: sc.loadPad || 0 });
s.setScene({ supports: sc.supports.map(x => ({ ...x, fix: 'xyz' })) }); s.setPatchLoad({ ...sc.load }); await s.init();
const qs = dev.createQuerySet({ type: 'timestamp', count: 2 }), res = dev.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
const rb = dev.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
const step = k => { for (let i = 0; i < k; i++) { const e = dev.createCommandEncoder(); s.encodeStep(e); dev.queue.submit([e.finish()]); } };
const js = [];
at = 0;
for (const m of MARKS) {
  step(m - at);
  const ms = [];
  for (let b = 0; b < BLOCKS; b++) {
    const enc = dev.createCommandEncoder();
    enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0 } }).end();
    for (let k = 0; k < PER; k++) s.encodeStep(enc);
    enc.beginComputePass({ timestampWrites: { querySet: qs, endOfPassWriteIndex: 1 } }).end();
    enc.resolveQuerySet(qs, 0, 2, res, 0); enc.copyBufferToBuffer(res, 0, rb, 0, 16);
    dev.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const t = new BigInt64Array(rb.getMappedRange().slice(0)); rb.unmap();
    ms.push(Number(t[1] - t[0]) / 1e6 / PER);
  }
  ms.sort((a, b) => a - b);
  js.push(`min ${ms[0].toFixed(3)} ms/update, median ${ms[BLOCKS >> 1].toFixed(3)}, max ${ms[BLOCKS - 1].toFixed(3)}`);
  at = m + PER * BLOCKS;
}
console.log(`${dims.join('x')} ${scene}, ${BLOCKS} blocks of ${PER} updates (C++ build ${BUILD})`);
MARKS.forEach((m, i) => { console.log(`  from update ${m}:  JS  ${js[i]}`); console.log(`                     C++ ${cpp[i].replace(/^time:.*?: /, '')}`); });
process.exit(0);
