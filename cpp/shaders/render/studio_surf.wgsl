// composite the supports / arrows that lie before the next volume sample at tc
{
    let tc = ${TC};
    if (!wallDone && tW < 1e8 && tW <= min(tc, tA)) {
      wallDone = true;
      let pw = o + tW * d;
      // hatched violet slab; the stripes are box-filtered over the pixel footprint
      let fwd = max(tW * pixA * 33.0, 1e-4);
      let hd = abs(fract((pw.x + pw.y + pw.z) * 22.0 - 0.09 + 0.5) - 0.5);
      let hatch = clamp((0.09 - hd) / fwd + 0.5, 0.0, 1.0);
      let wc = mix(vec3f(0.80, 0.70, 1.55), vec3f(0.34, 0.25, 1.0), hatch);
      let aw = mix(0.5, 0.9, hatch);
      cFlat += Tr * aw * wc; Tr *= 1.0 - aw;
    }
    if (!arrowDone && tA < 1e8 && tA <= tc) {
      arrowDone = true;
      let pa = o + tA * d;
      let la = shade(arrowNormal(pa), 1.0, -d, pa.y, vec3f(0.80, 0.10, 0.08), vec3f(0.04), 0.4, 0.0);
      cFlat += Tr * aA * (la.amb + la.dir + la.env);
      Tr *= 1.0 - aA;
    }
  }
