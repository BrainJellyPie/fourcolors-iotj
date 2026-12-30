"""Unique address in every frame and a shortened reading; arrival times as the only evidence for the sender.
Short frame: address of D bits and the last w = r + s - D bits of the reading (r natural width, s free bits). The gateway restores the leading bits
from the last received reading and the usual daily change. Long frame: full reading, sent if a change over one to three reports exceeds half of the range of w bits."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy.optimize import linear_sum_assignment as lsa
BITS = dict(heat=20, museum=10, work=10, school=13, valley=11, snow=11, homes=8, traffic=10)


def shortened(name, s, seed=0, ploss=.05, K=3):
    S = st.commission(name, seed); n = S['net']; X = np.rint(n.X[..., 0] / n.q[0]).astype(np.int64); T0, Tt, N, D = n.T0, n.T - n.T0, n.N, S['D']; lost = st.losses(Tt, N, ploss, seed); w = BITS[name] + s - D
    if s >= D: return dict(bits=BITS[name], long=0., acc=100.)
    if w <= 0: return dict(bits=w, long=1., acc=100.)
    W = 2 ** w; pr = n.prof[..., 0] / n.q[0]; shift = lambda t, g: sum(pr[(n.tod[t] - a) % n.P] for a in range(g)); val = X[T0 - 1].astype(float); last = np.full(N, T0 - 1); L = right = tot = 0
    for t in range(T0, T0 + Tt):
        x = X[t]; need = np.zeros(N, bool)
        for g in range(1, K + 1): need |= np.abs(x - X[t - g] - np.rint(shift(t, g))) >= W / 2
        got = ~lost[t - T0]; L += need[got].sum(); tot += got.sum()
        for i in np.flatnonzero(got):
            if need[i]: val[i] = x[i]
            else:
                c = np.rint(val[i] + sum(pr[(n.tod[t] - a) % n.P, i] for a in range(t - last[i]))); lo = c - W // 2; val[i] = lo + ((x[i] - lo) % W)
            right += val[i] == x[i]; last[i] = t
    return dict(bits=w, long=float(L / tot), acc=float(100 * right / tot))


def arrival(jit, seed, al, be, equal, N=128, T=672, I=900., ppm=20., loss=.05, wander=2., warm=192):
    """Tracks the phase and the rate of each clock and assigns the messages of a slot by the smallest squared deviations."""
    rg = np.random.default_rng(seed); true = np.arange(N) * I / N if equal else rg.uniform(0, I, N); r = rg.uniform(-ppm, ppm, N) * 1e-6; A = []; step = lambda t: (r + wander * 1e-6 * np.sin(2 * np.pi * t / 96 + np.arange(N))) * I
    for t in range(1, warm + 1): true = true + step(t); A.append(true + rg.uniform(-jit, jit, N))
    A = np.array(A); tt = np.arange(1, warm + 1); rate = ((tt - tt.mean())[:, None] * (A - A.mean(0))).sum(0) / ((tt - tt.mean()) ** 2).sum(); est = A.mean(0) + rate * (warm - tt.mean()); seen = np.full(N, warm); ok = tot = 0
    for t in range(warm + 1, warm + T + 1):
        true = true + step(t); got = np.flatnonzero(rg.random(N) > loss); arr = true[got] + rg.uniform(-jit, jit, len(got)); pred = est + rate * (t - seen); d = (arr[None] - pred[:, None] + I / 2) % I - I / 2; i, j = lsa(np.minimum(d ** 2, (20 * jit + 1) ** 2))
        for a, b in zip(i, j):
            ok += got[b] == a; tot += 1
            if abs(d[a, b]) < 4 * jit + .5: g = t - seen[a]; est[a] = pred[a] + al * d[a, b]; rate[a] += be * d[a, b] / g; seen[a] = t
    return 100 * ok / tot


if __name__ == '__main__':
    c = [{n: [shortened(n, s, k) for s in range(8)] for n in BITS} for k in (0, 1, 2)]; o = dict(cost=c[0], cost3=c, arrival={})
    for eq in (False, True):
        for j in (.02, .1, 1., 10., 100.): o['arrival'][f'{int(eq)} {j}'] = float(max(np.mean([arrival(j, k, a, b, eq) for k in range(2)]) for a, b in ((.4, .05), (.2, .01), (.1, .003), (.05, .0007))))
    json.dump(o, open(f'{RES}/shortened.json', 'w'), indent=1); print('mean bytes per message', [round(float(np.mean([v['long'] for z in y.values() for v in z])), 3) for y in c], 'lowest share of restored readings', min(v['acc'] for y in c for z in y.values() for v in z)); print(o['arrival'])
