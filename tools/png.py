# render phi (.f32, nely x nelx, y up) to PNG: python tools/png.py file.f32 nelx nely out.png [scale]
import sys, numpy as np
from PIL import Image
a = np.fromfile(sys.argv[1], dtype=np.float32).reshape(int(sys.argv[3]), int(sys.argv[2]))[::-1]
s = int(sys.argv[5]) if len(sys.argv) > 5 else 2
img = (255 * (1 - np.clip(a, 0, 1))).astype(np.uint8)
Image.fromarray(img).resize((a.shape[1] * s, a.shape[0] * s), Image.NEAREST).save(sys.argv[4])
