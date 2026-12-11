// Migration check: the WGSL that the C++ library builds from cpp/shaders/render/*.wgsl equals what src/render3d_fast.js
// generates, for a set of renderer configurations (comments and whitespace aside). The JS shader text is captured from
// device.createShaderModule, so src/ is used as it is.
// usage: node render_wgsl_compare.mjs
import fs from 'fs';
import { getDevice, tool, squash, firstDiff, OUT, JS_ROOT } from './common.mjs';
const { VolumeRendererFast } = await import(JS_ROOT + 'src/render3d_fast.js');

const { dev } = await getDevice();
const dims = [64, 32, 32];
const phi = dev.createBuffer({ size: dims[0] * dims[1] * dims[2] * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
const s = { nelx: dims[0], nely: dims[1], nelz: dims[2], phi };
const W = 64, H = 64;
const plain = { shadows: false, ao: 0, ground: false, tone: 'none', dither: false, preint: false, jitter: true, smoothNormals: false };
// name (argument of topopt_wgsl_dump) -> options of VolumeRendererFast
const CONFIGS = {
  'studio': { smooth: 0 },
  'studio-smooth1': { smooth: 1 },
  'studio-smooth2-ao6': { smooth: 2, studio: { ao: 6 } },
  'studio-ao3': { smooth: 0, studio: { ao: 3 } },
  'studio-ao1-nobrick': { smooth: 0, brick: 0, studio: { ao: 1 } },
  'studio-plain': { smooth: 0, studio: plain },
  'classic': { smooth: 0, look: 'classic' },
  'classic-smooth2': { smooth: 2, look: 'classic' },
};
const captured = [];
const orig = dev.createShaderModule.bind(dev);
dev.createShaderModule = d => { captured.push(d.code); return orig(d); };
const tex = dev.createTexture({ size: [W, H], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT });
const stex = dev.createTexture({ size: [W, H], format: 'rgba8unorm', usage: GPUTextureUsage.STORAGE_BINDING });
let bad = 0, total = 0;
for (const [name, o] of Object.entries(CONFIGS)) {
  const st = o.look !== 'classic', F = { shadows: true, ao: 4, smoothNormals: true, ...(o.studio || {}) };
  const js = {};
  captured.length = 0;
  const R = new VolumeRendererFast(dev, s, { width: W, height: H, ...o });
  const order = ['pack', ...(o.smooth > 1 ? ['blur0', 'blur1', 'blur2'] : []), 'grad', ...(o.brick === 0 ? [] : ['bricks']),
    ...(st && (F.shadows || F.ao > 0 || F.smoothNormals) ? ['occ0', 'occN', ...(F.smoothNormals ? ['nt'] : [])] : []), 'march.compute'];
  if (captured.length !== order.length) throw new Error(`${name}: ${captured.length} modules, expected ${order.length}`);
  order.forEach((k, i) => js[k] = captured[i]);
  const enc = dev.createCommandEncoder();
  captured.length = 0; R.encodeToStorage(enc, stex.createView(), 'rgba8unorm'); js['march.rgba8unorm'] = captured[0];
  captured.length = 0; R.encodeTo(enc, tex.createView(), 'rgba8unorm'); js[st ? 'blit' : 'march.fragment'] = captured[0];
  if (st) {
    const R2 = new VolumeRendererFast(dev, s, { width: W, height: H, ...o, present: 'fragment' });
    captured.length = 0; R2.encodeTo(enc, tex.createView(), 'rgba8unorm'); js['march.fragment'] = captured[0];
  }
  const dir = `${OUT}wgsl/${name}`;
  fs.rmSync(dir, { recursive: true, force: true });
  tool('topopt_wgsl_dump', [dir, name]);
  for (const [k, code] of Object.entries(js)) {
    total++;
    const file = `${dir}/render.${k}.wgsl`;
    if (!fs.existsSync(file)) { bad++; console.log(`${name} / ${k}: MISSING in the C++ dump`); continue; }
    const d = firstDiff(squash(code), squash(fs.readFileSync(file, 'utf8')));
    if (d) { bad++; console.log(`${name} / ${k}: DIFFERENT at ${d.at}\n   js : ${d.a}\n   cpp: ${d.b}`); }
  }
  // variants the C++ side has that the JS run did not create (only bgra8unorm storage is expected)
  for (const f of fs.readdirSync(dir)) {
    const k = f.replace(/^render\./, '').replace(/\.wgsl$/, '');
    if (!(k in js) && k !== 'march.bgra8unorm') console.log(`${name} / ${k}: only in the C++ dump`);
  }
}
console.log(bad ? `${bad} of ${total} shader variants differ` : `all ${total} shader variants are identical (comments and whitespace aside)`);
process.exit(bad ? 1 : 0);
