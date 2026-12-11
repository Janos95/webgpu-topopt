// per-cell hash for the dither (unbiased rounding to 8 bits)
fn hash4(x: vec4u, y: u32, z: u32) -> vec4u {
  var h = (x * 0x9E3779B1u) ^ vec4u(y * 0x85EBCA77u) ^ vec4u(z * 0xC2B2AE3Du);
  h ^= h >> vec4u(15u); h *= 0x2C1B3C6Du; h ^= h >> vec4u(12u); h *= 0x297A2D39u; h ^= h >> vec4u(15u);
  return h;
}
