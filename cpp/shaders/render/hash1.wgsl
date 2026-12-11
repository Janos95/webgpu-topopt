fn hash3(x: u32, y: u32, z: u32) -> vec3f {
  var h = vec3u((x * 0x9E3779B1u) ^ (y * 0x85EBCA77u) ^ (z * 0xC2B2AE3Du)) + vec3u(0u, 0x68E31DA4u, 0xB5297A4Du);
  h ^= h >> vec3u(15u); h *= 0x2C1B3C6Du; h ^= h >> vec3u(12u); h *= 0x297A2D39u; h ^= h >> vec3u(15u);
  return vec3f(h >> vec3u(8u)) / 16777216.0;
}
fn q8(t: vec3f, r: vec3f) -> vec4f { return vec4f(min(floor(clamp(t, vec3f(0.0), vec3f(1.0)) * 255.0 + r), vec3f(255.0)) / 255.0, 1.0); }
