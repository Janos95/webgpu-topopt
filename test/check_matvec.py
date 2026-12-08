import json, numpy as np
d = json.load(open('out/mv.json'))
nelx, nely = d['nelx'], d['nely']; K0 = np.array(d['K0']).reshape(8, 8)
E = np.array(d['E']); fr = np.array(d['fr']); x = np.array(d['x']); y = np.array(d['y']); idg = np.array(d['id'])
def assemble(nex, ney, Kel):
    nnx = nex + 1; n = 2 * nnx * (ney + 1); K = np.zeros((n, n))
    for ey in range(ney):
        for ex in range(nex):
            n0 = ey * nnx + ex; nd = [n0, n0 + 1, n0 + nnx + 1, n0 + nnx]
            dofs = [2 * q + c for q in nd for c in (0, 1)]
            K[np.ix_(dofs, dofs)] += Kel(ey * nex + ex)
    return K
K = assemble(nelx, nely, lambda e: E[e] * K0)
M = np.diag(fr); Km = M @ K @ M
print('matvec err', np.abs(Km @ x - y).max(), 'scale', np.abs(y).max())
dg = np.diag(Km); idr = np.where(dg > 0, fr / np.where(dg > 0, dg, 1), 0)
print('invdiag err', np.abs(idr - idg).max())
# Galerkin check level 1
nnxf = nelx + 1; nexc, neyc = nelx // 2, nely // 2; nnxc = nexc + 1
P = np.zeros((2 * nnxf * (nely + 1), 2 * nnxc * (neyc + 1)))
for iy in range(nely + 1):
    for ix in range(nelx + 1):
        X, Y = ix / 2, iy / 2
        for J in range(neyc + 1):
            for I in range(nexc + 1):
                w = max(0, 1 - abs(X - I)) * max(0, 1 - abs(Y - J))
                if w > 0:
                    for c in (0, 1): P[2 * (iy * nnxf + ix) + c, 2 * (J * nnxc + I) + c] = w
Kc = P.T @ Km @ P
KE1 = np.array(d['KE1']).reshape(-1, 8, 8)
Kc_g = assemble(nexc, neyc, lambda e: KE1[e])
print('galerkin err', np.abs(Kc - Kc_g).max(), 'scale', np.abs(Kc).max())
