# Exact (float64, sparse direct) objective for every saved frame of an experiment run.
# python tools/truth.py out/exp/jump_256x128 [methods...]
import sys, json, os, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from multiprocessing import Pool

def k0_64(nu):
    c = 1/(1-nu*nu); D = np.array([[c, c*nu, 0], [c*nu, c, 0], [0, 0, c*(1-nu)/2]])
    g = [-1/np.sqrt(3), 1/np.sqrt(3)]; xi = [[-1,-1],[1,-1],[1,1],[-1,1]]; K = np.zeros((8,8))
    for a in g:
        for b in g:
            B = np.zeros((3,8))
            for i in range(4):
                dx = 0.5*xi[i][0]*(1+xi[i][1]*b); dy = 0.5*xi[i][1]*(1+xi[i][0]*a)
                B[0,2*i]=dx; B[1,2*i+1]=dy; B[2,2*i]=dy; B[2,2*i+1]=dx
            K += 0.25*B.T@D@B
    return K

G = {}
def setup(nelx, nely, o, Cref):
    G.update(nelx=nelx, nely=nely, o=o, Cref=Cref, K0=k0_64(o['nu']))
    nnx = nelx+1; ex, ey = np.meshgrid(np.arange(nelx), np.arange(nely))
    n0 = (ey*nnx+ex).ravel(); nd = np.stack([n0, n0+1, n0+nnx+1, n0+nnx], 1)
    dofs = np.stack([2*nd, 2*nd+1], 2).reshape(-1, 8)
    G['rows'] = np.repeat(dofs, 8, 1).ravel(); G['cols'] = np.tile(dofs, (1, 8)).ravel(); G['ndof'] = 2*nnx*(nely+1)

def objective(args):
    phi, f, fr = args
    o = G['o']; nelx, nely = G['nelx'], G['nely']
    t = np.clip(phi.astype(np.float64), 0, 1)
    E = o['emin'] + t**o['pen']*(o['e0']-o['emin'])
    vals = (E[:, None]*G['K0'].ravel()[None, :]).ravel()
    K = sp.csc_matrix((vals, (G['rows'], G['cols'])), shape=(G['ndof'],)*2)
    free = np.where(fr > 0.5)[0]
    u = np.zeros(G['ndof']); u[free] = spl.spsolve(K[free][:, free], f[free].astype(np.float64))
    C = f @ u / G['Cref']
    p = phi.astype(np.float64).reshape(nely, nelx); eps = o['eps']; N = nelx*nely
    edge = np.sum((p[:, 1:]-p[:, :-1])**2) + np.sum((p[1:]-p[:-1])**2)
    psi = np.sum(p**2*(1-p)**2)
    gamn = o['gamma']/(np.sqrt(2)/6*nely)
    vol = o['volPenalty']*p.mean(); per = gamn*(0.5*eps*edge + psi/eps)
    return dict(J=C+vol+per, C=C, vol=vol, per=per, volFrac=p.mean())

def run(d, m):
    log = json.load(open(f'{d}/{m}.json')); nelx, nely = log['nelx'], log['nely']
    fr = np.fromfile(f'{d}/{m}.frames.f32', dtype=np.float32).reshape(-1, nelx*nely)
    nd = 2*(nelx+1)*(nely+1)
    scenes = []
    i = 0
    while os.path.exists(f'{d}/{m}.scene{i}.f32'):
        a = np.fromfile(f'{d}/{m}.scene{i}.f32', dtype=np.float32); scenes.append((a[:nd], a[nd:])); i += 1
    jobs = [(fr[j], *scenes[log['frames'][j]['scene']]) for j in range(len(fr))]
    with Pool(min(30, os.cpu_count()), initializer=setup, initargs=(nelx, nely, log['opts'], log['Cref'])) as pool:
        res = pool.map(objective, jobs, chunksize=2)
    out = [dict(t=log['frames'][j]['t'], k=log['frames'][j]['k'], video=log['frames'][j].get('video', True), **res[j]) for j in range(len(res))]
    json.dump(out, open(f'{d}/{m}.truth.json', 'w'))
    print(m, 'frames', len(out), 'final J', round(out[-1]['J'], 4))

if __name__ == '__main__':
    d = sys.argv[1]
    ms = sys.argv[2:] or sorted({f.split('.')[0] for f in os.listdir(d) if f.endswith('.json') and '.truth' not in f})
    for m in ms: run(d, m)
