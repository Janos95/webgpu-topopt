// Pixel comparison of the C++ renderer (cpp/, tool topopt_render_check) against the retired src/render3d_fast.js
// (Node/Dawn) for the same phi field, camera, load and supports: the view uniforms bit for bit, and the image through
// all three output paths (storage buffer, color attachment as the page uses, storage texture). The phi fields come
// from the JS solver (300 updates of the scene, or 30 for a gray early design) and are cached in the output directory.
// usage: node render_compare.mjs [--time]
import fs from 'fs';
import { getDevice, tool, OUT, JS_ROOT } from './common.mjs';
const { VolumeRendererFast } = await import(JS_ROOT + 'src/render3d_fast.js');
const { TopOpt3DFast } = await import(JS_ROOT + 'src/topopt3d_fast.js');

const TIME = process.argv.includes('--time');
const { dev } = await getDevice();
const corners4 = f => [[0, 0], [0, 1], [1, 0], [1, 1]].map(([a, b]) => ({ rect: f(a, b) }));
const SCENES = { // as in demo/main3d.js
  base: { supports: [{ rect: [0, 0, 0, 0, 1, 1] }], load: { cx: 0.92, cy: 0.5, cz: 0.5, w: 0.06, F: 1 }, gamma: 0.35, cam: { el: 0.36, dist: 3.1 } },
  corners: { supports: corners4((a, b) => [0, a ? 0.82 : 0, b ? 0.82 : 0, 0, a ? 1 : 0.18, b ? 1 : 0.18]), load: { cx: 0.92, cy: 0.5, cz: 0.5, w: 0.06, F: 1 }, gamma: 0.18, cam: { el: 0.36, dist: 3.1 } },
  deck: { supports: corners4((a, b) => [a ? 0.95 : 0, 0, b ? 0.9 : 0, a ? 1 : 0.05, 0, b ? 1 : 0.1]), load: { cx: 0.5, cy: 1, cz: 0.5, w: 0.96, wz: 0.96, F: 1 }, gamma: 0.14, loadPad: 2, cam: { el: 0.30, dist: 3.8 } },
};
// the design of a scene after `updates` updates (file of nx * ny * nz f32)
async function field(scene, dims, updates) {
  const file = `${OUT}render/fields/${scene}_${dims.join('x')}_u${updates}.f32`;
  if (fs.existsSync(file)) return file;
  const sc = SCENES[scene], s = new TopOpt3DFast(dev, ...dims, { gamma: sc.gamma, loadPad: sc.loadPad || 0 });
  s.setScene({ supports: sc.supports.map(x => ({ ...x, fix: 'xyz' })) }); s.setPatchLoad({ ...sc.load }); await s.init();
  for (let i = 0; i < updates; i++) { const e = dev.createCommandEncoder(); s.encodeStep(e); dev.queue.submit([e.finish()]); if (i % 20 === 19) await dev.queue.onSubmittedWorkDone(); }
  const bytes = dims[0] * dims[1] * dims[2] * 4, rb = dev.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const e = dev.createCommandEncoder(); e.copyBufferToBuffer(s.phi, 0, rb, 0, bytes); dev.queue.submit([e.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  fs.mkdirSync(`${OUT}render/fields`, { recursive: true });
  fs.writeFileSync(file, new Uint8Array(rb.getMappedRange()));
  rb.unmap(); rb.destroy(); s.destroy();
  return file;
}
const D256 = [256, 128, 128], D512 = [512, 256, 256];
const CASES = [
  { name: 'deck256_studio', scene: 'deck', dims: D256, o: { smooth: 0 } },
  { name: 'base512_studio', scene: 'base', dims: D512, o: { smooth: 0 } },
  { name: 'deck256_gray_studio', scene: 'deck', dims: D256, updates: 30, o: { smooth: 0 } },
  { name: 'corners256_studio_moved', scene: 'corners', dims: D256, o: { smooth: 0 }, cam: { az: -0.4, el: 0.9, dist: 2.2 }, load: { cx: 0.6, cy: 0.8, cz: 0.3 } },
  { name: 'base256_studio_smooth1', scene: 'base', dims: D256, o: { smooth: 1 } },
  { name: 'corners256_classic', scene: 'corners', dims: D256, o: { smooth: 0, look: 'classic' } },
  { name: 'deck256_classic_smooth2', scene: 'deck', dims: D256, o: { smooth: 2, look: 'classic' } },
  { name: 'base512_studio_4k', scene: 'base', dims: D512, o: { smooth: 0 }, size: [1920, 1080] },
  // footbridge view: no load arrows, six supports, clearance box (plain and highlighted), camera target
  { name: 'fb256_studio_box', scene: 'deck', dims: D256, o: { smooth: 0 }, fb: { highlight: false, cz: 0.5 } },
  { name: 'fb512_studio_box_hl_1080', scene: 'deck', dims: D512, o: { smooth: 0 }, size: [1920, 1080], fb: { highlight: true, cz: 1.44 } },
  { name: 'fb256_classic', scene: 'deck', dims: D256, o: { smooth: 0, look: 'classic' }, fb: { highlight: false, cz: 0.9 } },
];
const FB = await import(JS_ROOT + 'src/footbridge.js');
function diff(a, b) {
  let max = 0, sum = 0, n1 = 0;
  for (let i = 0; i < a.length; i += 4) {
    let m = 0;
    for (let c = 0; c < 4; c++) { const d = Math.abs(a[i + c] - b[i + c]); sum += d; if (d > m) m = d; }
    if (m > max) max = m; if (m >= 1) n1++;
  }
  return { max, n1, text: max === 0 ? 'identical' : `max ${max}, mean ${(sum / a.length).toFixed(6)}, ${n1} of ${a.length / 4} pixels differ` };
}
let fails = 0;
for (const c of CASES) {
  const [W, H] = c.size || [1280, 720], sc = SCENES[c.scene], dims = c.dims;
  const file = await field(c.scene, dims, c.updates || 300);
  const raw = fs.readFileSync(file);
  const phi = dev.createBuffer({ size: raw.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  dev.queue.writeBuffer(phi, 0, raw);
  const s = { nelx: dims[0], nely: dims[1], nelz: dims[2], phi };
  const fbCfg = c.fb ? FB.defaultFootbridgeConfig(2, 1) : null;
  const cam = c.fb ? { ...fbCfg.cam } : { az: 0.75, fov: 32, ...sc.cam, ...(c.cam || {}) }, load = c.fb ? { mode: 'ribbon', arrows: false } : { ...sc.load, ...(c.load || {}) };
  const supports = c.fb ? [...fbCfg.supports, { rect: [0.4, 0, 0.4, 0.6, 0, 0.6] }, { rect: [0.2, 0, 0, 0.3, 0.1, 0.1] }] : sc.supports;
  const extra = c.fb ? { clearBox: { ...fbCfg.clearBox, cz: c.fb.cz, highlight: c.fb.highlight } } : null;
  const R = new VolumeRendererFast(dev, s, { width: W, height: H, ...c.o });
  // the uniform block that setView writes
  let uni = null;
  const wb = dev.queue.writeBuffer.bind(dev.queue);
  dev.queue.writeBuffer = (buf, off, data, ...rest) => { if (buf === R.U) uni = new Float32Array(data); return wb(buf, off, data, ...rest); };
  R.setView(cam, load, supports, extra);
  dev.queue.writeBuffer = wb;
  const jsBuf = await R.read();
  const trb = dev.createBuffer({ size: W * H * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const readTex = async (usage, draw) => {
    const tex = dev.createTexture({ size: [W, H], format: 'rgba8unorm', usage: usage | GPUTextureUsage.COPY_SRC });
    const enc = dev.createCommandEncoder();
    draw(enc, tex.createView());
    enc.copyTextureToBuffer({ texture: tex }, { buffer: trb, bytesPerRow: W * 4 }, [W, H]);
    dev.queue.submit([enc.finish()]);
    await trb.mapAsync(GPUMapMode.READ);
    const px = new Uint8Array(trb.getMappedRange().slice(0)); trb.unmap(); tex.destroy();
    return px;
  };
  const jsTo = await readTex(GPUTextureUsage.RENDER_ATTACHMENT, (enc, v) => R.encodeTo(enc, v, 'rgba8unorm'));
  const jsSt = await readTex(GPUTextureUsage.STORAGE_BINDING, (enc, v) => R.encodeToStorage(enc, v, 'rgba8unorm'));
  // the same case through the C++ library
  const dir = `${OUT}render/${c.name}`;
  fs.mkdirSync(dir, { recursive: true });
  const lines = [`grid ${dims.join(' ')}`, `size ${W} ${H}`, `look ${c.o.look || 'studio'}`, `smooth ${c.o.smooth}`, `brick ${c.o.brick ?? 8}`,
    `cam ${cam.az} ${cam.el} ${cam.dist} ${cam.fov} ${cam.sigma ?? 12} ${cam.power ?? 8}`,
    ...(c.fb ? ['arrows 0', `target ${cam.target.join(' ')}`, (b => `clearbox ${b.cx - b.sx / 2} ${b.cy - b.sy / 2} ${b.cz - b.sz / 2} ${b.cx + b.sx / 2} ${b.cy + b.sy / 2} ${b.cz + b.sz / 2} ${b.highlight ? 1 : 0}`)(extra.clearBox)]
      : [`load ${load.cx} ${load.cy} ${load.cz} ${load.w} ${load.wz ?? -1} ${load.F}`]),
    ...supports.map(sp => `support ${sp.rect.join(' ')}`)];
  fs.writeFileSync(`${dir}/case.txt`, lines.join('\n') + '\n');
  const log = tool('topopt_render_check', [`${dir}/case.txt`, file, dir, ...(TIME ? ['--time'] : [])], { quiet: true });
  const ub8 = fs.readFileSync(`${dir}/uniforms.f32`);
  const cu = new Float32Array(ub8.buffer.slice(ub8.byteOffset, ub8.byteOffset + ub8.byteLength));
  let ub = 0; const ju = new Uint32Array(uni.buffer, uni.byteOffset, uni.length), cuu = new Uint32Array(cu.buffer);
  if (ju.length !== cuu.length) ub = 999;
  for (let i = 0; i < Math.min(ju.length, cuu.length); i++) if (ju[i] !== cuu[i]) { ub++; if (ub <= 3) console.log(`   uniform f[${i}]: js ${uni[i]} cpp ${cu[i]}`); }
  const rd = n => new Uint8Array(fs.readFileSync(`${dir}/${n}.rgba`));
  const d1 = diff(jsBuf, rd('encode')), d2 = diff(jsTo, rd('encodeTo')), d3 = diff(jsSt, rd('encodeToStorage'));
  const ok = ub === 0 && d1.max === 0 && d2.max === 0 && d3.max === 0;
  if (!ok) fails++;
  console.log(`${c.name} (${dims.join('x')}, ${W}x${H}): uniforms ${ub ? ub + ' words differ' : 'identical'} | buffer ${d1.text} | attachment ${d2.text} | storage texture ${d3.text}`);
  if (TIME) {
    // JS timing of the same path (volume + march into a color attachment), min over repeats
    const qs = dev.createQuerySet({ type: 'timestamp', count: 2 }), res = dev.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const rb = dev.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const tex = dev.createTexture({ size: [W, H], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT }), view = tex.createView();
    const ms = [];
    for (let rep = 0; rep < 40; rep++) {
      const enc = dev.createCommandEncoder();
      enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0 } }).end();
      R.encodeTo(enc, view, 'rgba8unorm');
      enc.beginComputePass({ timestampWrites: { querySet: qs, endOfPassWriteIndex: 1 } }).end();
      enc.resolveQuerySet(qs, 0, 2, res, 0); enc.copyBufferToBuffer(res, 0, rb, 0, 16);
      dev.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const t = new BigInt64Array(rb.getMappedRange().slice(0)); rb.unmap();
      ms.push(Number(t[1] - t[0]) / 1e6);
    }
    ms.sort((a, b) => a - b);
    console.log(`   JS  volume+march min ${ms[0].toFixed(3)} ms median ${ms[20].toFixed(3)} ms`);
    console.log('   C++ ' + log.trim().split('\n').filter(l => l.startsWith('timing')).join(' ').replace(/^timing encodeTo [^:]*: /, ''));
  }
  phi.destroy();
}
console.log(fails ? `${fails} of ${CASES.length} cases differ` : `all ${CASES.length} cases identical`);
process.exit(fails ? 1 : 0);
