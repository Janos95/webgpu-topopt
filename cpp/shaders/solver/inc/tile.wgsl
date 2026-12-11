#if SPARSE
  // sparse dispatch: workgroup wid.x handles the wid.x-th active tile of the kernel's tiling
  let tId = textureLoad(TILES, vec2u((wid.x + 4u) & 255u, (wid.x + 4u) >> 8u), 0).r;
  let tnx = textureLoad(TILES, vec2u(1u, 0u), 0).r;
  let tny = textureLoad(TILES, vec2u(2u, 0u), 0).r;
  let tw = vec3u(tId % tnx, (tId / tnx) % tny, tId / (tnx * tny));
#else
  let tw = wid;
#endif
