// Scripted interaction timelines. Coordinates normalized to the domain (x right, y up).
const pin = (x, y, w = 0.012) => ({ rect: [Math.max(0, x - w), y, Math.min(1, x + w), y], fix: 'xy' });
const topLoad = { x: 0.5, y: 1, fx: 0, fy: -1, r: 0.03 };
const lerp = (a, b, s) => a + (b - a) * Math.min(1, Math.max(0, s));

export const SCENARIOS = {
  // right pin jumps inward at t=3s: the old right leg becomes useless, a new leg must form
  jump: {
    duration: 7, opts: { volPenalty: 3 },
    scene: t => ({ key: t < 3 ? 'A' : 'B', loads: [topLoad], supports: [pin(0, 0), pin(t < 3 ? 1 : 0.62, 0)] }),
  },
  // right pin is dragged continuously from x=1 to x=0.62 between t=2.5s and t=6s
  drag: {
    duration: 8.5, opts: { volPenalty: 3 },
    scene: t => {
      const x = lerp(1, 0.62, (t - 2.5) / 3.5);
      return { key: 'x' + x.toFixed(3), loads: [topLoad], supports: [pin(0, 0), pin(x, 0)] };
    },
  },
};

export const METHODS = {
  'lbfgs-tight': { step: 'lbfgs', opts: {} },
  'lbfgs-1cycle': { step: 'lbfgs1', opts: { stateSteps: 1 } },
  'mm-1cycle': { step: 'mm', opts: { stateSteps: 1 } },
  'mm-tight': { step: 'mm', opts: { stateSteps: 0, tightState: true, gate: 0 } },
  'mm-2cycle': { step: 'mm', opts: { stateSteps: 2 } },
};
