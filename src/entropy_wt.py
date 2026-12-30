"""Identity entropy that uses only what the definition allows: the readings of the slot without their senders and all earlier readings with their senders.
The input for the shared change is left out, because it is computed from the changes of the other sensors in the same slot, that is, from their true senders.
H2 also uses the readings of the next slot with their senders; the inputs of the model are formed anew for each candidate reading of the present slot."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numba as nb
from common import *
from model import feats, level_ref, EPS


@nb.njit(cache=True, fastmath=True, error_model='numpy')
def diag(U, V, lev, S, par, hq, eps, FL):
    N, Q = U.shape; o = np.empty(N); u = np.empty(Q); v = np.empty(Q); lv = np.empty(Q)
    for i in range(N):
        for z in range(Q): u[z] = U[i, z] / S[i, z]; lv[z] = lev[i, z] / S[i, z]; v[z] = V[i, z] / S[i, z]
        o[i] = np.log(core.transition(u, v, lv, par[i], hq[i], eps, FL[i, i]) + 1e-300)
    return o


def one(com, seed=0, k1=200, k2=0):
    S = st.commission(com, seed); n, sm, cm = S['net'], S['sm'], S['cm']; H = n.X[:n.T0].copy(); CF = np.ones((n.T0, n.N)); ts = cm.ts; pick = lambda a, k: a[np.linspace(0, len(a) - 1, min(k, len(a))).astype(int)]; h1 = []; h0 = []; h2 = []

    def L1(t, shared):
        x = feats(n, H, CF, t, 1); lv = level_ref(n, H, t, 1)
        if shared: e = (H[t] - H[t - 1]) / n.S - sm.mean1(x, (lv - H[t - 1]) / n.S); f, c = sm.shared(e, np.ones(n.N)); x = feats(n, H, CF, t, 1, f, c)
        return core.loglik_matrix(H[t - 1], H[t], lv, n.S, sm.par(x), n.hq, EPS, n.usual(t, H[t]))
    for t in pick(ts, k1): h1.append(core.bethe_entropy(L1(t, False), 60)); h0.append(core.bethe_entropy(L1(t, True), 60))
    N = n.N; I = np.arange(N)
    for t in pick(ts[ts < n.T0 - 1], k2) if k2 else []:
        L = L1(t, False); FL = n.usual(t + 1, H[t + 1]); true = H[t].copy()
        for k in range(N):
            j = (I + k) % N; H[t] = true[j]; L[I, j] += diag(H[t], H[t + 1], level_ref(n, H, t + 1, 1), n.S, sm.par(feats(n, H, CF, t + 1, 1)), n.hq, EPS, FL)
        H[t] = true; h2.append(core.bethe_entropy(L, 60))
    return dict(N=N, H1=float(np.mean(h1)), Hshared=float(np.mean(h0)), H2=float(np.mean(h2)) if h2 else None)


if __name__ == '__main__':
    F = f'{RES}/entropy_wt.json'; o = json.load(open(F)) if os.path.exists(F) else {}; t = time.time(); B = ['valley', 'school', 'work', 'snow', 'heat', 'museum', 'homes', 'traffic']
    for c in B + [f'valley{m}' for m in (1, 2, 5, 10, 30, 60)] + ['school_two', 'valley_two', 'snow_two', 'snow_one', 'homesN32', 'homesN64', 'homesN256', 'trafficN32', 'trafficN64', 'trafficN256', 'heatN32', 'museumN32', 'homesN512']:
        if c in o: continue
        o[c] = one(c, 0, 200 if c in B else 60 if c == 'homesN512' else 150, 100 if c in B else 0); json.dump(o, open(F, 'w'), indent=0); print(c, {k: round(v, 3) for k, v in o[c].items() if v is not None}, round(time.time() - t), 's', flush=True)
