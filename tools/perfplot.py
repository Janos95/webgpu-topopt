import json, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
gs = json.load(open('out/perf/perf_gs.json'))['results']; ja = json.load(open('out/perf/perf_jacobi.json'))['results']
SURF = '#fcfcfb'; INK = '#0b0b0b'; INK2 = '#52514e'; GRID = '#e2e1dc'
plt.rcParams.update({'font.family': 'Noto Sans', 'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), dpi=150, facecolor=SURF)
for ax in (a1, a2):
    ax.set_facecolor(SURF); ax.grid(True, color=GRID, lw=0.8); ax.tick_params(length=0)
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
    for s in ['left', 'bottom']: ax.spines[s].set_color(GRID)
d = [r['dofs'] / 1e6 for r in gs]
for res, lab, col in [(gs, 'Gauss–Seidel smoother (default)', '#2a78d6'), (ja, 'Jacobi smoother', '#eb6834')]:
    x = [r['dofs'] / 1e6 for r in res]; y = [r['throughput_ms'] for r in res]
    a1.plot(x, y, color=col, lw=2, marker='o', ms=7, mec=SURF, mew=2, label=lab)
    a1.annotate(f'{y[-1]:.1f} ms', (x[-1], y[-1]), xytext=(6, 0), textcoords='offset points', va='center', color=INK2, fontsize=9)
a1.set_xscale('log'); a1.set_yscale('log')
a1.set_xticks(d); a1.set_xticklabels([f"{r['size'].replace('x', '×')}\n{r['dofs']/1e6:.2g}M DOF" for r in gs], fontsize=8)
a1.minorticks_off()
a1.set_yticks([0.5, 1, 2, 4, 8]); a1.set_yticklabels(['0.5', '1', '2', '4', '8']); a1.set_ylim(0.45, 11)
a1.set_ylabel('ms per design update (pipelined)')
a1.set_title('MM, 1 V-cycle per update: cost vs grid size', loc='left', fontsize=11, color=INK)
a1.legend(frameon=False, fontsize=9, loc='upper left')
# phase breakdown (GS), stacked horizontal bars with a 2px surface gap
phases = [('state', 'state tracking (1 PCG step, V-cycle)', '#2a78d6'), ('update', 'E update + hierarchy rebuild', '#eb6834'), ('design', 'MM design steps + reductions', '#1baf7a')]
ylab = [r['size'].replace('x', '×') for r in gs]
left = np.zeros(len(gs))
for key, lab, col in phases:
    v = np.array([r['gpu_phase_ms'][key] + (r['gpu_phase_ms']['stats'] if key == 'design' else 0) for r in gs])
    a2.barh(range(len(gs)), v, left=left, color=col, height=0.6, label=lab, edgecolor=SURF, linewidth=2)
    left += v
for i, r in enumerate(gs):
    a2.text(left[i] + 0.1, i, f"{r['gpu_total_ms']:.2f} ms GPU", va='center', fontsize=9, color=INK2)
a2.set_yticks(range(len(gs))); a2.set_yticklabels(ylab)
a2.set_xlabel('GPU time per update (timestamp queries), ms')
a2.set_xlim(0, max(left) * 1.25)
a2.set_title('Where the time goes (Gauss–Seidel)', loc='left', fontsize=11, color=INK)
a2.legend(frameon=False, fontsize=9, loc='lower right')
a2.grid(axis='y', visible=False)
fig.tight_layout()
fig.savefig('out/perf/perf.png', facecolor=SURF)
