// Activity bricks: 4^3 cells each, one bit per brick, 32 bricks of an x-row per word.
struct BrickU {
  nex: u32, ney: u32, nez: u32, nbx: u32,
  nby: u32, nbz: u32, wpr: u32, rings: u32,
  tol: f32, nnx: u32, nny: u32, nnz: u32,
  // bricks that are always active (the load patch): an inclusive box, on = 0 for none
  lx0: u32, lx1: u32, ly0: u32, ly1: u32,
  lz0: u32, lz1: u32, lon: u32, maskStride: u32,
};
