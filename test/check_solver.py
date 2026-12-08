import json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
d = json.load(open('out/check.json'))
nelx, nely = d['nelx'], d['nely']; K0 = np.array(d['K0']).reshape(8, 8)
E = np.array(d['E']); f = np.array(d['f']); fr = np.array(d['fr']); u = np.array(d['u'])
nnx = nelx + 1; rows = []; cols = []; vals = []
for ey in range(nely):
    for ex in range(nelx):
        n0 = ey * nnx + ex; nd = [n0, n0 + 1, n0 + nnx + 1, n0 + nnx]
        dofs = [2 * n + c for n in nd for c in (0, 1)]
        Ke = E[ey * nelx + ex] * K0
        for a in range(8):
            for b in range(8):
                rows.append(dofs[a]); cols.append(dofs[b]); vals.append(Ke[a, b])
K = sp.csr_matrix((vals, (rows, cols)), shape=(len(f), len(f)))
free = np.where(fr > 0.5)[0]
ur = np.zeros_like(f); ur[free] = spl.spsolve(K[free][:, free].tocsc(), f[free])
C = f @ ur; Cg = f @ (u * fr)
print(f"compliance ref {C:.8g} gpu {Cg:.8g} relerr {abs(C - Cg) / C:.2e}; |u-uref|/|uref| = {np.linalg.norm(u * fr - ur) / np.linalg.norm(ur):.2e}")
uf = u * fr
res = f - K @ uf; res[fr < 0.5] = 0
print("true rel residual of gpu u:", np.linalg.norm(res) / np.linalg.norm(f))
print("max |E| range", E.min(), E.max())
rg = np.array(d['rg'])
print('gpu-computed true residual', np.linalg.norm(rg), ' diff to np residual', np.linalg.norm(rg - res))
i = np.argmax(np.abs(rg - res)); print('worst dof', i, 'node', i//2, (i//2) % (nelx+1), (i//2)//(nelx+1), 'gpu', rg[i], 'np', res[i], 'f', f[i], 'fr', fr[i])
# float64 element matrix (exactly translation invariant)
def k0_64(nu=0.3):
    c = 1/(1-nu*nu); D = np.array([[c, c*nu, 0], [c*nu, c, 0], [0, 0, c*(1-nu)/2]])
    g = [-1/np.sqrt(3), 1/np.sqrt(3)]; xi = [[-1,-1],[1,-1],[1,1],[-1,1]]; K = np.zeros((8,8))
    for a in g:
        for b in g:
            B = np.zeros((3,8))
            for i in range(4):
                dx = 0.25*xi[i][0]*(1+xi[i][1]*b)*2; dy = 0.25*xi[i][1]*(1+xi[i][0]*a)*2
                B[0,2*i]=dx; B[1,2*i+1]=dy; B[2,2*i]=dy; B[2,2*i+1]=dx
            K += 0.25*B.T@D@B
    return K
K64 = k0_64(); print('fp32 K0 row sums (x-transl):', np.abs(K0 @ np.tile([1,0],4)).max(), ' fp64:', np.abs(K64 @ np.tile([1,0],4)).max())
vals64 = []
for ey in range(nely):
    for ex in range(nelx):
        vals64.extend((E[ey*nelx+ex]*K64).ravel())
K2 = sp.csr_matrix((vals64, (rows, cols)), shape=(len(f), len(f)))
u2 = np.zeros_like(f); u2[free] = spl.spsolve(K2[free][:, free].tocsc(), f[free])
C2 = f @ u2
print(f"fp64-K0 reference compliance {C2:.8g}; gpu relerr vs it {abs(C2 - Cg)/C2:.2e}; ref(fp32 K0) vs ref(fp64 K0) {abs(C2-C)/C2:.2e}")
