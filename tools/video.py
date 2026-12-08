# Compose a side-by-side comparison video of experiment runs on a common wall-clock timeline.
# python tools/video.py out/exp/jump_256x128 out/videos/jump.mp4 "Support jumps at t = 3 s"
import sys, json, subprocess, bisect
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D, OUT, TITLE = sys.argv[1], sys.argv[2], sys.argv[3]
FFMPEG = 'node_modules/ffmpeg-static/ffmpeg'
FPS = 30
SURF = (252, 252, 251); INK = (11, 11, 11); INK2 = (82, 81, 78); MUTED = (140, 139, 134); GRID = (226, 225, 220)
SOLID = (40, 40, 44)
SUPPORT = (98, 80, 214); LOAD = (227, 73, 72)
METHODS = [  # (key, label, color) — categorical slots in fixed order
    ('mm-1cycle', 'MM bound · 1 V-cycle per update + gate', '#2a78d6'),
    ('lbfgs-1cycle', 'L-BFGS · 1 V-cycle per update, no safeguard', '#eb6834'),
    ('mm-tight', 'MM bound · tight solve per update', '#1baf7a'),
    ('lbfgs-tight', 'L-BFGS · tight solves + line search (baseline)', '#eda100'),
]
ORDER = ['lbfgs-tight', 'mm-tight', 'lbfgs-1cycle', 'mm-1cycle']  # panel order: row 1 tight, row 2 one-cycle
F = lambda s, b=False: ImageFont.truetype('/usr/share/fonts/truetype/noto/NotoSans-%s.ttf' % ('Bold' if b else 'Regular'), s)
hex2 = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))

runs = {}
for key, label, col in METHODS:
    log = json.load(open(f'{D}/{key}.json'))
    tr = json.load(open(f'{D}/{key}.truth.json'))
    nx, ny = log['nelx'], log['nely']
    fr = np.fromfile(f'{D}/{key}.frames.f32', dtype=np.float32).reshape(-1, ny, nx)
    ft = [f['t'] for f in log['frames']]
    it_t = [i['t'] for i in log['iters']]
    runs[key] = dict(log=log, tr=tr, fr=fr, ft=ft, it_t=it_t, label=label, col=hex2(col), hex=col)
dur = max(r['ft'][-1] for r in runs.values())
dur = json.load(open(f'{D}/{METHODS[0][0]}.json'))['iters'][-1]['t']
nx, ny = runs[ORDER[0]]['log']['nelx'], runs[ORDER[0]]['log']['nely']
S = 512 // nx if nx <= 512 else 1
PW, PH = nx * S, ny * S
M, GAP, HDR, TOP = 16, 16, 48, 64
W = M * 2 + PW * 2 + GAP
CH = 300
H = TOP + 2 * (HDR + PH + 12) + 8 + 18 + CH + 10
H += H % 2

# ---------------- static chart background (exact objective vs wall-clock time)
dpi = 100
fig = plt.figure(figsize=((W - 2 * M) / dpi, CH / dpi), dpi=dpi, facecolor=np.array(SURF) / 255)
ax = fig.add_axes([0.07, 0.17, 0.9, 0.76])
ax.set_facecolor(np.array(SURF) / 255)
for key, label, col in METHODS:
    tr = runs[key]['tr']
    ax.plot([x['t'] for x in tr], [x['J'] for x in tr], color=col, lw=2, solid_capstyle='round')
ax.set_yscale('log')
jmin = min(min(x['J'] for x in r['tr']) for r in runs.values())
ax.set_ylim(jmin * 0.9, max(max(x['J'] for x in r['tr']) for r in runs.values()) * 1.6)
ax.set_xlim(0, dur)
ax.grid(True, which='major', color=np.array(GRID) / 255, lw=0.8)
for s in ['top', 'right']: ax.spines[s].set_visible(False)
for s in ['left', 'bottom']: ax.spines[s].set_color(np.array(GRID) / 255)
ax.tick_params(colors=np.array(INK2) / 255, labelsize=9, length=0)
ax.set_xlabel('wall-clock compute time (s)', color=np.array(INK2) / 255, fontsize=9)
ax.set_ylabel('objective J (exact, fp64)', color=np.array(INK2) / 255, fontsize=9)
scenes = runs['mm-1cycle']['log']['scenes']
if len(scenes) == 2:
    ax.axvline(scenes[1]['t'], color=np.array(MUTED) / 255, lw=1, ls=(0, (3, 3)))
    ax.text(scenes[1]['t'] - 0.05, jmin * 2.2, 'support moved', color=np.array(INK2) / 255, fontsize=9, va='bottom', ha='right')
elif len(scenes) > 2:
    t0, t1 = scenes[1]['t'], scenes[-1]['t']
    ax.axvspan(t0, t1, color=np.array(GRID) / 255, alpha=0.5, lw=0)
    ax.text((t0 + t1) / 2, jmin * 2.2, 'support being dragged', color=np.array(INK2) / 255, fontsize=9, va='bottom', ha='center')
fig.canvas.draw()
bg = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
tdata = ax.transData
def to_px(t, J):
    x, y = tdata.transform((t, J))
    return x, bg.shape[0] - y
plt.close(fig)

f_t, f_b, f_s = F(19, True), F(14, True), F(13)

def last_le(arr, t):
    i = bisect.bisect_right(arr, t) - 1
    return max(i, 0)

def panel(key, t):
    r = runs[key]
    i = last_le(r['ft'], t)
    a = r['fr'][i][::-1]
    v = np.clip(a, 0, 1)[..., None]
    rgb = (np.array(SURF)[None, None] * (1 - v) + np.array(SOLID)[None, None] * v).astype(np.uint8)
    im = Image.fromarray(rgb).resize((PW, PH), Image.NEAREST)
    d = ImageDraw.Draw(im)
    sc = r['log']['scenes'][r['log']['frames'][i]['scene']]['scene']
    for s in sc['supports']:
        if 'rect' in s:
            x0, y0, x1, y1 = s['rect']; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        else:
            cx, cy = s['x'], s['y']
        px, py = cx * PW, (1 - cy) * PH
        d.polygon([(px, py - 16), (px - 9, py), (px + 9, py)], fill=SUPPORT)
    for l in sc['loads']:
        px, py = l['x'] * PW, (1 - l['y']) * PH
        d.line([(px, py + 2), (px, py + 26)], fill=LOAD, width=3)
        d.polygon([(px, py + 34), (px - 7, py + 22), (px + 7, py + 22)], fill=LOAD)
    return im, i

def truth_at(key, t):
    tr = runs[key]['tr']
    ts = [x['t'] for x in tr]
    return tr[last_le(ts, t)]

ref = min(x['J'] for x in runs['mm-1cycle']['tr'][-5:])
proc = subprocess.Popen([FFMPEG, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                         '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', '-preset', 'slow', '-movflags', '+faststart', OUT], stdin=subprocess.PIPE)
nfr = int(dur * FPS) + FPS  # hold the last frame for 1 s
lab = {k: (l, c) for k, l, c in METHODS}
for fi in range(nfr):
    t = min(fi / FPS, dur)
    img = Image.new('RGB', (W, H), SURF)
    d = ImageDraw.Draw(img)
    d.text((M, 14), TITLE, font=f_t, fill=INK)
    d.text((M, 40), f'2D phase-field topology optimization · {nx}×{ny} elements · WebGPU (Dawn) on {runs["mm-1cycle"]["log"]["gpu"].split(":")[0]} · t = {t:4.2f} s',
           font=f_s, fill=INK2)
    for pi, key in enumerate(ORDER):
        row, colm = divmod(pi, 2)
        x0 = M + colm * (PW + GAP); y0 = TOP + row * (HDR + PH + 12)
        r = runs[key]
        im, i = panel(key, t)
        img.paste(im, (x0, y0 + HDR))
        d.rectangle([x0, y0 + HDR, x0 + PW - 1, y0 + HDR + PH - 1], outline=GRID)
        k = r['log']['frames'][i]['k']
        tr = truth_at(key, t)
        d.rounded_rectangle([x0, y0 + 9, x0 + 12, y0 + 21], radius=3, fill=r['col'])
        d.text((x0 + 19, y0 + 5), r['label'], font=f_b, fill=INK)
        ms = (t * 1000 / k) if k else 0
        stat = f'{k:,} design updates · {ms:.1f} ms per update · J = {tr["J"]:.4f}'
        d.text((x0 + 19, y0 + 25), stat, font=f_s, fill=INK2)
    cy0 = TOP + 2 * (HDR + PH + 12) + 8
    d.text((M, cy0 - 2), f'Exact objective (fp64 re-solve of each frame) · converged optimum after the edit: J* = {ref:.4f}', font=f_s, fill=INK2)
    chart = Image.fromarray(bg)
    cd = ImageDraw.Draw(chart)
    x, _ = to_px(t, 1)
    cd.line([(x, 0), (x, chart.height - 40)], fill=MUTED, width=1)
    for key, label, col in METHODS:
        J = truth_at(key, t)['J']
        px, py = to_px(t, J)
        cd.ellipse([px - 5, py - 5, px + 5, py + 5], fill=SURF)
        cd.ellipse([px - 4, py - 4, px + 4, py + 4], fill=hex2(col))
    img.paste(chart, (M, cy0 + 18))
    proc.stdin.write(img.tobytes())
proc.stdin.close(); proc.wait()
print('wrote', OUT, nfr, 'frames', f'{W}x{H}')
