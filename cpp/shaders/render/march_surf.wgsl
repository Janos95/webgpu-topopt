// composite the wall / arrows that lie before the next volume sample at tc
{
    let tc = ${TC};
    if (!wallDone && tW < 1e8 && tW <= min(tc, tA)) {
      wallDone = true;
      let pw = o + tW * d;
      let hatch = fract((pw.x + pw.y + pw.z) * 22.0) < 0.18;
      let wc = select(vec3f(0.62, 0.56, 0.92), vec3f(0.38, 0.31, 0.84), hatch);
      let aw = select(0.55, 0.9, hatch);
      amb += Tr * aw * wc; Tr *= 1.0 - aw;
    }
    if (!arrowDone && tA < 1e8 && tA <= tc) {
      arrowDone = true;
      let na = arrowNormal(o + tA * d);
      let red = vec3f(0.89, 0.29, 0.28);
      amb += Tr * red * (0.45 + 0.55 * max(dot(na, L), 0.0) + 0.25 * pow(max(dot(reflect(-L, na), -d), 0.0), 24.0));
      Tr = 0.0;
    }
  }
