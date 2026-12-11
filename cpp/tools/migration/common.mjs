// shared by the comparison scripts: Node/Dawn device, paths, running the C++ check tools
import { create, globals } from 'webgpu';
Object.assign(globalThis, globals);
import { execFileSync } from 'child_process';
import { ROOT, OUT, JS_ROOT } from './jsref.mjs';
export { ROOT, OUT, JS_ROOT };

const { requestDevice3D } = await import(JS_ROOT + 'src/topopt3d.js');
// The C++ build to compare. Bit-for-bit agreement needs the Dawn revision of the Node webgpu package: the `ref` build.
export const BUILD = process.env.TOPOPT_BUILD || ROOT + 'cpp/build/ref/';

export async function getDevice() {
  const gpu = globalThis.__g = create(['disable-dawn-features=timestamp_quantization']); // keep alive (GC of it crashes dawn.node)
  const ad = globalThis.__ad = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  const dev = globalThis.__dev = await requestDevice3D(ad);
  let nerr = 0; dev.onuncapturederror = e => { if (nerr++ < 3) console.error('GPU error:', (e.error?.message || '').slice(0, 1500)); };
  return { dev, ad };
}
export function tool(name, args, opts = {}) {
  return execFileSync(BUILD + 'apps/' + name, args, { encoding: 'utf8', stdio: ['ignore', 'pipe', opts.quiet ? 'ignore' : 'inherit'], maxBuffer: 1 << 28 });
}
// WGSL text without comments and whitespace (what must agree between the JS generators and the C++ templates)
export const squash = code => code.replace(/\/\/[^\n]*/g, '').replace(/\s+/g, '');
export function firstDiff(a, b) {
  let i = 0; while (i < a.length && i < b.length && a[i] === b[i]) i++;
  return i === a.length && i === b.length ? null : { at: i, a: a.slice(Math.max(0, i - 60), i + 60), b: b.slice(Math.max(0, i - 60), i + 60) };
}
