// Transmittance pyramid, level l from level l - 1 (see occ0.wgsl)
#include "render/hash1.wgsl"
@group(0) @binding(0) var S: texture_3d<f32>;
@group(0) @binding(1) var D: texture_storage_3d<rgba8unorm, write>;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (any(g >= textureDimensions(D))) { return; }
  let m = vec3i(textureDimensions(S)) - 1; let b = vec3i(g) * 2;
  let c000 = textureLoad(S, min(b, m), 0); let c100 = textureLoad(S, min(b + vec3i(1, 0, 0), m), 0);
  let c010 = textureLoad(S, min(b + vec3i(0, 1, 0), m), 0); let c110 = textureLoad(S, min(b + vec3i(1, 1, 0), m), 0);
  let c001 = textureLoad(S, min(b + vec3i(0, 0, 1), m), 0); let c101 = textureLoad(S, min(b + vec3i(1, 0, 1), m), 0);
  let c011 = textureLoad(S, min(b + vec3i(0, 1, 1), m), 0); let c111 = textureLoad(S, min(b + vec3i(1, 1, 1), m), 0);
  let t = 0.25 * vec3f(c000.x * c100.x + c010.x * c110.x + c001.x * c101.x + c011.x * c111.x,
                       c000.y * c010.y + c100.y * c110.y + c001.y * c011.y + c101.y * c111.y,
                       c000.z * c001.z + c100.z * c101.z + c010.z * c011.z + c110.z * c111.z);
  let mean = 0.125 * (c000.a + c100.a + c010.a + c110.a + c001.a + c101.a + c011.a + c111.a);
  textureStore(D, vec3i(g), vec4f(q8(t, hash3(g.x, g.y, g.z + 977u * u32(m.x))).rgb, mean));
}
