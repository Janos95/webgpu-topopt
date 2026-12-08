# python tools/frames.py dir method t1,t2,... out.png
import sys, json, numpy as np
from PIL import Image
d, m = sys.argv[1], sys.argv[2]
log = json.load(open(f'{d}/{m}.json')); nx, ny = log['nelx'], log['nely']
fr = np.fromfile(f'{d}/{m}.frames.f32', dtype=np.float32).reshape(-1, ny, nx)
ts = [float(x) for x in sys.argv[3].split(',')]
ims = []
for t in ts:
    i = min(range(len(log['frames'])), key=lambda j: abs(log['frames'][j]['t'] - t))
    a = fr[i][::-1]; ims.append((255 * (1 - np.clip(a, 0, 1))).astype(np.uint8))
gap = np.full((ny, 4), 128, np.uint8)
row = np.concatenate(sum([[im, gap] for im in ims], [])[:-1], axis=1)
Image.fromarray(row).save(sys.argv[4])
