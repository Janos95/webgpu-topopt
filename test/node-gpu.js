import { create, globals } from 'webgpu';
Object.assign(globalThis, globals);
export async function getDevice() {
  const gpu = globalThis.__dawnGPU = create(['disable-dawn-features=timestamp_quantization']); // keep instance alive (GC of it crashes dawn.node)
  const ad = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  const feats = ad.features.has('timestamp-query') ? ['timestamp-query'] : [];
  const dev = await ad.requestDevice({ requiredFeatures: feats });
  dev.onuncapturederror = e => { console.error('GPU error:', e.error?.message); };
  globalThis.__dawnAdapter = ad;
  return { dev, info: ad.info };
}
