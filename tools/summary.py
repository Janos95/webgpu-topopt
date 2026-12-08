# Summary metrics for the experiments -> out/summary.json
import json, numpy as np
JSTAR = 0.76074  # converged optimum for the post-edit configuration (long from-scratch L-BFGS and MM runs agree)
M = ['lbfgs-tight', 'lbfgs-1cycle', 'mm-tight', 'mm-2cycle', 'mm-1cycle']
out = {'Jstar': JSTAR, 'jump': {}, 'drag': {}, 'descent': {}}
def load(sc, m):
    log = json.load(open(f'out/exp/{sc}_256x128/{m}.json')); tr = json.load(open(f'out/exp/{sc}_256x128/{m}.truth.json'))
    return log, tr
for m in M:
    log, tr = load('jump', m)
    te = log['scenes'][1]['t']
    post = [x for x in tr if x['t'] > te]
    def first_within(tol):
        for x in post:
            if x['J'] <= JSTAR * (1 + tol): return round(x['t'] - te, 3)
        return None
    dts = [i['dt'] for i in log['iters']]
    pre = [x for x in tr if x['t'] < te]
    out['jump'][m] = dict(updates=len(log['iters']), median_ms=float(np.median(dts)), J_before_edit=pre[-1]['J'],
        J_peak=max(x['J'] for x in post), recover_to_10pct_s=first_within(0.10), recover_to_1pct_s=first_within(0.01),
        J_final=tr[-1]['J'], gap_final_pct=100 * (tr[-1]['J'] / JSTAR - 1))
    log, tr = load('drag', m)
    t0, t1 = 2.5, log['scenes'][-1]['t']
    during = [x['J'] for x in tr if t0 <= x['t'] <= t1]
    after = [x for x in tr if x['t'] > t1]
    rec = next((round(x['t'] - t1, 3) for x in after if x['J'] <= JSTAR * 1.01), None)
    out['drag'][m] = dict(updates=len(log['iters']), median_ms=float(np.median([i['dt'] for i in log['iters']])),
        J_max_during_drag=max(during), J_median_during_drag=float(np.median(during)), J_final=tr[-1]['J'],
        within_1pct_after_drag_end_s=rec)
# descent analysis: every-iteration exact objective in two windows of the jump scenario (mm-1cycle)
for w in ['descent', 'descent2']:
    log = json.load(open(f'out/exp/{w}/mm-1cycle.json')); tr = json.load(open(f'out/exp/{w}/mm-1cycle.truth.json'))
    its = log['iters']
    dense = [x for x in tr if not x['video'] or True]
    # consecutive frames that are consecutive iterations
    inc = dec = same = 0; worst = 0.0; gate_closed = 0; ninner = 0; acc = 0
    est_err = []
    for a, b in zip(tr, tr[1:]):
        if b['k'] != a['k'] + 1: continue
        ch = its[a['k']]['ch']
        moved = any(c >= 0 for c in ch)
        ninner += len(ch); acc += sum(c >= 0 for c in ch)
        if not moved: gate_closed += 1; continue
        d = b['J'] - a['J']
        if d > 1e-9 * abs(a['J']): inc += 1; worst = max(worst, d / a['J'])
        elif d < -1e-9 * abs(a['J']): dec += 1
        else: same += 1
    for x in tr:
        k = x['k']
        if k < len(its) and its[k]['J'] is not None: est_err.append(abs(its[k]['J'] - x['J']) / x['J'])
    out['descent'][w] = dict(window=[tr[0]['t'], tr[-1]['t']], updates=inc + dec + same + gate_closed, design_moves=inc + dec + same,
        gate_closed=gate_closed, exact_increase=inc, exact_decrease=dec, unchanged=same, worst_increase_rel=worst,
        inner_steps=ninner, inner_accepted=acc, est_vs_exact_rel_err_median=float(np.median(est_err)), est_vs_exact_rel_err_p90=float(np.percentile(est_err, 90)))
# steady-state tracking accuracy of the 1-cycle estimate (pre-edit, jump run)
log, tr = load('jump', 'mm-1cycle'); its = log['iters']
e = [abs(its[x['k']]['J'] - x['J']) / x['J'] for x in tr if 1.0 < x['t'] < 3.0 and its[x['k']]['J'] is not None]
out['tracking_steady_rel_err_median'] = float(np.median(e))
json.dump(out, open('out/summary.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
