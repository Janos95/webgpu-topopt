// Smooth normals: Sobel gradient ([-1 0 1] along the axis, [1 2 1]/4 across) of the mean phi of the pyramid's voxels
// (alpha channel of level j + 1, voxels of 4 * 2^j cells), outside of the domain empty. The smoothing across removes
// the voxel-period ripple that a plain central difference shows on thin oblique plates. Stored as rgba16float.
@group(0) @binding(0) var S: texture_3d<f32>;
@group(0) @binding(1) var D: texture_storage_3d<rgba16float, write>;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let n = vec3i(textureDimensions(D));
  let c = vec3i(g);
  if (any(c >= n)) { return; }
  var v: array<f32, 27>;
  for (var k = 0; k < 27; k++) {
    let q = c + vec3i(k % 3, (k / 3) % 3, k / 9) - 1;
    v[k] = 0.0;
    if (all(q >= vec3i(0)) && all(q < n)) { v[k] = textureLoad(S, q, 0).a; }
  }
  var gr = vec3f(0.0);
  for (var j = 0; j < 3; j++) { for (var i = 0; i < 3; i++) {
    let w = f32((2 - abs(i - 1)) * (2 - abs(j - 1))) / 16.0;
    gr += w * vec3f(v[2 + 3 * i + 9 * j] - v[3 * i + 9 * j], v[i + 6 + 9 * j] - v[i + 9 * j], v[i + 3 * j + 18] - v[i + 3 * j]);
  } }
  textureStore(D, c, vec4f(gr, v[13]));
}
