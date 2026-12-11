// Bit-for-bit comparison of the C++ solver (cpp/, tool topopt_solver_check) against src/topopt3d_fast.js (Node/Dawn):
// the same scripted session runs in both, and phi, the scalar slots and the displacement are compared byte by byte
// at several points. Also compares the WGSL text of every pipeline, and the footbridge geometry (primitives,
// centerline, load glyph) of cpp/apps/common/footbridge.cpp against src/footbridge.js.
// Sessions: base, corners, deck for 300 updates; a 12-step load-pad drag on the deck; the footbridge (f32 Krylov
// vectors, ribbon load, regions) with a spline drag and a clearance-box drag; regions without ribbon load; the
// standard scenes with f32 Krylov vectors.
// usage: node solver_compare.mjs [n=32,64] [--only=substring]     n: grid 2n x n x n
import fs from 'fs';
import { execFileSync } from 'child_process';
import { getDevice, tool, squash, OUT, BUILD, JS_ROOT } from './common.mjs';
const { TopOpt3DFast } = await import(JS_ROOT + 'src/topopt3d_fast.js');
const FBM = await import(JS_ROOT + 'src/footbridge.js');

const ns = (process.argv[2] && !process.argv[2].startsWith('--') ? process.argv[2] : '32,64').split(',').map(Number);
const only = (process.argv.find(a => a.startsWith('--only=')) || '').slice(7);
const { dev } = await getDevice();
const corners4 = f => [[0, 0], [0, 1], [1, 0], [1, 1]].map(([a, b]) => ({ rect: f(a, b) }));
const SCENES = { // as on the page
  base: { supports: [{ rect: [0, 0, 0, 0, 1, 1] }], load: { cx: 0.92, cy: 0.5, cz: 0.5, w: 0.06, F: 1 }, gamma: 0.35 },
  corners: { supports: corners4((a, b) => [0, a ? 0.82 : 0, b ? 0.82 : 0, 0, a ? 1 : 0.18, b ? 1 : 0.18]), load: { cx: 0.92, cy: 0.5, cz: 0.5, w: 0.06, F: 1 }, gamma: 0.18 },
  deck: { supports: corners4((a, b) => [a ? 0.95 : 0, 0, b ? 0.9 : 0, a ? 1 : 0.05, 0, b ? 1 : 0.1]), load: { cx: 0.5, cy: 1, cz: 0.5, w: 0.96, wz: 0.96, F: 1 }, gamma: 0.14, loadPad: 2 },
};
const loadLine = l => `load ${l.cx} ${l.cy} ${l.cz} ${l.w} ${l.wz ?? -1} ${l.F}`;
const primLine = p => { const b = p.b || p.a; return `prim ${p.kind} ${p.role} ${p.a.join(' ')} ${b.join(' ')} ${p.r || 0} ${p.t || 0} ${p.flags || 0} ${p.headroom || 0} ${p.headroomWidthFrac || 0}`; };
const pad4 = u => String(u).padStart(4, '0');
// a session: list of commands for topopt_solver_check; the JS side interprets the same list
function session(n, scene, kind) {
  const cmds = [], Lx = 2, Lz = 1;
  const run = marks => { let at = 0; for (const u of marks) { cmds.push(`steps ${u - at}`, `dump u${pad4(u)}`); at = u; } };
  if (scene === 'footbridge') {
    const cfg = FBM.defaultFootbridgeConfig(Lx, Lz);
    const prims = (points, clearBox) => FBM.buildFootbridgePrimitives({ points, deckWidth: cfg.deckWidth, deckThickness: cfg.deckThickCells / n, headroom: cfg.headroom,
      headroomWidthFrac: cfg.headroomWidthFrac, segments: cfg.segments, clearBox }).prims;
    const set = (points, box) => { for (const p of prims(points, box)) cmds.push(primLine(p)); cmds.push(`setprims 1 ${cfg.totalF}`); };
    cmds.push(`param gamma ${cfg.gamma}`, `param volPenalty ${cfg.volPenalty}`, `param f16Krylov ${kind === 'f16' ? 1 : 0}`);
    for (const sp of cfg.supports) cmds.push(`support ${sp.rect.join(' ')}`);
    set(cfg.points, cfg.clearBox);
    cmds.push('init', 'dump u0000');
    run(kind === 'f16' ? [1, 2, 20] : [1, 2, 10, 50, 100, 200]);
    if (kind !== 'f16') {
      // drag the second control point sideways (12 steps, one update each), then push the clearance box under the deck
      for (let k = 1; k <= 12; k++) { set(cfg.points.map((p, i) => i === 1 ? [p[0], p[1], 0.5 - 0.22 * k / 12] : p), cfg.clearBox); cmds.push('steps 1'); if (k % 6 === 0) cmds.push(`dump spline${pad4(k)}`); }
      const pts = cfg.points.map((p, i) => i === 1 ? [p[0], p[1], 0.28] : p);
      cmds.push('steps 30', 'dump splinedone');
      for (let k = 1; k <= 12; k++) { set(pts, { ...cfg.clearBox, cz: 1.44 - 0.94 * k / 12 }); cmds.push('steps 1'); if (k % 6 === 0) cmds.push(`dump box${pad4(k)}`); }
      cmds.push('steps 60', 'dump after');
    }
  } else if (scene === 'regions') { // prescribed regions next to a patch load (no ribbon load)
    const sc = SCENES.base;
    const P = dx => [{ kind: 1, role: 2, a: [0.6 + dx, 0.2, 0.2], b: [1.0 + dx, 0.45, 0.8] }, { kind: 4, role: 1, a: [1.5, 0.7 - dx, 0.5], r: 0.12 }, { kind: 3, role: 1, a: [0.3, 0.3, 0.2], b: [0.5 + dx, 0.6, 0.8], r: 0.06 }];
    cmds.push(`param gamma ${sc.gamma}`, `param f16Krylov ${kind === 'f32' ? 0 : 1}`, ...sc.supports.map(sp => `support ${sp.rect.join(' ')}`), loadLine(sc.load));
    for (const p of P(0)) cmds.push(primLine(p)); cmds.push('setprims 0 1', 'init', 'dump u0000');
    run([1, 10, 60]);
    for (let k = 1; k <= 6; k++) { for (const p of P(0.03 * k)) cmds.push(primLine(p)); cmds.push('setprims 0 1', 'steps 1'); }
    cmds.push('dump moved', 'steps 40', 'dump after');
  } else {
    const sc = SCENES[scene];
    cmds.push(`param gamma ${sc.gamma}`, `param loadPad ${sc.loadPad || 0}`, `param f16Krylov ${kind === 'f32' ? 0 : 1}`);
    for (const sp of sc.supports) cmds.push(`support ${sp.rect.join(' ')}`);
    cmds.push(loadLine(sc.load), 'init', 'dump u0000');
    if (kind === 'run') run([1, 2, 10, 50, 100, 200, 300]);
    else if (kind === 'f32') run([1, 2, 10, 60]);
    else if (kind === 'drag') { // converge at the top, drag the pad down in 12 steps (one update each), then settle
      cmds.push('steps 300', 'dump before');
      for (let k = 1; k <= 12; k++) { cmds.push(loadLine({ ...sc.load, cy: 1 - 0.5 * k / 12 }), 'steps 1'); if (k % 4 === 0) cmds.push(`dump drag${String(k).padStart(2, '0')}`); }
      cmds.push('steps 100', 'dump after');
    }
  }
  cmds.push('shaders', 'stats');
  return cmds;
}
async function runJS(dims, cmds, dir) {
  const params = {}, supports = [];
  let s = null, prims = [], pending = null;
  const need = () => { if (!s) { const { f16Krylov, ...o } = params; s = new TopOpt3DFast(dev, ...dims, { ...o, ...(f16Krylov === 0 ? { packMG: false, packL0Z: false, packP: false } : {}) });
    s.setScene({ supports: supports.map(rect => ({ rect, fix: 'xyz' })) }); } return s; };
  const codes = [];
  for (const c of cmds) {
    const [cmd, ...a] = c.split(' ');
    if (cmd === 'param') params[a[0]] = +a[1];
    else if (cmd === 'support') supports.push(a.map(Number));
    else if (cmd === 'load') { const [cx, cy, cz, w, wz, F] = a.map(Number); need().setPatchLoad({ cx, cy, cz, w, ...(wz >= 0 ? { wz } : {}), F }); }
    else if (cmd === 'prim') { const v = a.map(Number); prims.push({ kind: v[0], role: v[1], a: v.slice(2, 5), b: v.slice(5, 8), r: v[8], t: v[9], flags: v[10], headroom: v[11], headroomWidthFrac: v[12] }); }
    else if (cmd === 'setprims') {
      const o = { ribbonLoad: a[0] !== '0', totalF: +a[1] };
      if (need().iter > 0 || pending) pending = { prims, o }; else s.setPrimitives(prims, o); // after init: with the next update, in its encoder
      prims = [];
    } else if (cmd === 'init') {
      const pipe = need().pipe.bind(s); const seen = new Set();
      s.pipe = (key, codeFn) => { if (!seen.has(key)) { seen.add(key); codes.push(codeFn()); } return pipe(key, codeFn); };
      await s.init();
      s.iterAfterInit = true;
    } else if (cmd === 'steps') for (let k = 0; k < +a[0]; k++) {
      const e = dev.createCommandEncoder();
      if (pending) { s.setPrimitives(pending.prims, { ...pending.o, encode: e }); pending = null; }
      s.encodeStep(e); dev.queue.submit([e.finish()]);
    } else if (cmd === 'dump') {
      const w = async (ext, buf, n) => fs.writeFileSync(`${dir}/${a[0]}.${ext}`, Buffer.from((await s.readBuffer(buf, n * 4)).buffer));
      await w('phi', s.phi, s.N); await w('S', s.S, 4096); await w('v', s.v, s.levels[0].nVec);
    }
  }
  const st = s.objFromS(await s.readBuffer(s.S, 4096 * 4));
  s.destroy();
  return { codes, J: st.J };
}
function cmpFile(a, b) {
  const x = fs.readFileSync(a), y = fs.readFileSync(b);
  if (x.length !== y.length) return `size ${x.length} vs ${y.length}`;
  if (x.equals(y)) return null;
  const fx = new Float32Array(x.buffer, x.byteOffset, x.length / 4), fy = new Float32Array(y.buffer, y.byteOffset, y.length / 4);
  let n = 0, first = -1, max = 0;
  for (let i = 0; i < fx.length; i++) if (x.readUInt32LE(4 * i) !== y.readUInt32LE(4 * i)) { n++; if (first < 0) first = i; max = Math.max(max, Math.abs(fx[i] - fy[i])); }
  return `${n} of ${fx.length} values differ (first at ${first}: ${fx[first]} vs ${fy[first]}; max |diff| ${max.toExponential(2)})`;
}
// --write-cases=DIR: the sessions as case files for the regression checks that need no JS (cpp/tests): fingerprints
// instead of dumps, plus a rendered image at the end
const casesDir = (process.argv.find(a => a.startsWith('--write-cases=')) || '').slice(14);
if (casesDir) {
  fs.mkdirSync(casesDir, { recursive: true });
  for (const n of ns) for (const [scene, kind] of [['base', 'run'], ['corners', 'run'], ['deck', 'run'], ['deck', 'drag'], ['footbridge', 'fb'], ['footbridge', 'f16'], ['regions', 'f16'], ['regions', 'f32'], ['base', 'f32'], ['deck', 'f32']]) {
    const dims = [2 * n, n, n];
    const cmds = session(n, scene, kind).filter(c => c !== 'shaders' && c !== 'stats').map(c => c.replace(/^dump /, 'hash '));
    fs.writeFileSync(`${casesDir}/${dims.join('x')}_${scene}_${kind}.txt`, [`grid ${dims.join(' ')}`, ...cmds, 'render 640 360 studio', 'render 320 180 classic'].join('\n') + '\n');
  }
  console.log('wrote case files to ' + casesDir);
  process.exit(0);
}
let fails = 0;
// footbridge geometry: C++ scene code against src/footbridge.js
if (!only || 'geometry'.includes(only)) {
  let bad = 0, count = 0;
  for (const [ny, p1z, p3z, p2y, boxcz] of [[64, 0.5, 0.5, 0.94, 1.44], [64, 0.28, 0.72, 0.94, 0.5], [256, 0.31, 0.66, 0.7, 0.9], [128, 0.5, 0.84, 0.98, -0.2], [32, 0.16, 0.5, 0.24, 1.0]]) {
    const cfg = FBM.defaultFootbridgeConfig(2, 1);
    cfg.points[1][2] = p1z; cfg.points[3][2] = p3z; cfg.points[2][1] = p2y; cfg.clearBox.cz = boxcz;
    const built = FBM.buildFootbridgePrimitives({ points: cfg.points, deckWidth: cfg.deckWidth, deckThickness: cfg.deckThickCells / ny, headroom: cfg.headroom,
      headroomWidthFrac: cfg.headroomWidthFrac, segments: cfg.segments, clearBox: cfg.clearBox });
    const g = FBM.sampleDistributedLoad(cfg.points, cfg.loadGlyph);
    const js = [...built.prims.flatMap(p => [p.kind, p.role, ...p.a, ...p.b, p.r, p.t, p.flags, p.headroom || 0, p.headroomWidthFrac || 0]), ...built.samples.flat(),
      g.length, g.arrowLen, ...g.arrows.flatMap(a => [...a.tip, ...a.tail, a.alpha]), ...g.rail.flat(), ...g.outerRails.flatMap(r => [r.alpha, ...r.pts.flat()])];
    const out = execFileSync(BUILD + 'apps/topopt_footbridge_dump', [2, 1, ny, p1z, p3z, p2y, boxcz].map(String), { encoding: 'utf8' });
    const cpp = out.split(/\s+/).filter(t => t !== '' && !/^[a-z]+$/.test(t)).map(Number);
    count += js.length;
    if (cpp.length !== js.length) { bad++; console.log(`geometry ny=${ny}: ${cpp.length} numbers from C++, ${js.length} from JS`); continue; }
    for (let i = 0; i < js.length; i++) if (!Object.is(js[i], cpp[i])) { bad++; if (bad < 4) console.log(`geometry ny=${ny}: number ${i}: js ${js[i]} cpp ${cpp[i]}`); }
  }
  if (bad) fails++;
  console.log(`footbridge geometry (primitives, centerline, load glyph; 5 configurations, ${count} doubles): ${bad ? bad + ' DIFFER' : 'identical'}`);
}
const SESSIONS = [['base', 'run'], ['corners', 'run'], ['deck', 'run'], ['deck', 'drag'], ['footbridge', 'fb'], ['footbridge', 'f16'], ['regions', 'f16'], ['regions', 'f32'], ['base', 'f32'], ['deck', 'f32']];
for (const n of ns) for (const [scene, kind] of SESSIONS) {
  const dims = [2 * n, n, n], name = `${dims.join('x')}_${scene}_${kind}`;
  if (only && !name.includes(only)) continue;
  const cmds = session(n, scene, kind);
  const jd = `${OUT}solver/${name}/js`, cd = `${OUT}solver/${name}/cpp`;
  for (const d of [jd, cd]) { fs.rmSync(d, { recursive: true, force: true }); fs.mkdirSync(d, { recursive: true }); }
  fs.writeFileSync(`${cd}/case.txt`, [`grid ${dims.join(' ')}`, ...cmds].join('\n') + '\n');
  let log;
  try { log = tool('topopt_solver_check', [`${cd}/case.txt`, cd], { quiet: false }); } catch (e) { fails++; console.log(`${name}: C++ tool FAILED`); continue; }
  const js = await runJS(dims, cmds, jd);
  // shader text: the same set of kernels on both sides
  const jsSet = new Set(js.codes.map(squash));
  const cppSet = new Set(fs.readdirSync(`${cd}/shaders`).map(f => squash(fs.readFileSync(`${cd}/shaders/${f}`, 'utf8'))));
  const onlyJs = [...jsSet].filter(c => !cppSet.has(c)).length, onlyCpp = [...cppSet].filter(c => !jsSet.has(c)).length;
  const dumps = cmds.filter(c => c.startsWith('dump ')).map(c => c.slice(5));
  const bad = [];
  for (const d of dumps) for (const ext of ['phi', 'S', 'v']) { const r = cmpFile(`${jd}/${d}.${ext}`, `${cd}/${d}.${ext}`); if (r) bad.push(`${d}.${ext}: ${r}`); }
  const ok = !bad.length && !onlyJs && !onlyCpp;
  if (!ok) fails++;
  else if (!process.env.KEEP_DUMPS) for (const d of [jd, cd]) for (const f of fs.readdirSync(d)) if (/\.(phi|S|v)$/.test(f)) fs.unlinkSync(`${d}/${f}`); // the fields are large (gigabytes at 512)
  console.log(`${name}: ${dumps.length} dumps x (phi, slots, displacement) ${bad.length ? 'DIFFER' : 'bit-identical'}; WGSL ${jsSet.size} kernels ${onlyJs || onlyCpp ? `DIFFER (${onlyJs} only in JS, ${onlyCpp} only in C++)` : 'identical'}; final J: JS ${js.J.toFixed(6)}, C++ ${(log.match(/update \d+: J ([\d.]+)/) || [])[1]}; ${log.trim().split('\n').filter(l => l.startsWith('init')).join('').replace('init: ', '')}`);
  for (const b of bad.slice(0, 6)) console.log('   ' + b);
}
console.log(fails ? `${fails} checks differ` : 'all sessions bit-identical');
process.exit(fails ? 1 : 0);
