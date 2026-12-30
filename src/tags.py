"""Tags and codes: what a device sends next to its reading, and which sensors could have sent it."""
import numpy as np, core


def value_edges(net, NB):
    """Ranges of the reading with equal shares of the installation data (first quantity)."""
    if NB <= 1: return None
    e = np.unique(np.quantile(net.X[:net.T0, :, 0].ravel(), np.arange(1, NB) / NB))
    return e


def bins_of(edges, v):
    return np.zeros(len(v), np.int64) if edges is None else np.searchsorted(edges, v, side='right')


class Fixed:
    """Tags of b bits from a table [slot, sensor, range of the reading]."""
    variable = False

    def __init__(s, net, tab, b, edges=None, name=''):
        s.net, s.tab, s.b, s.edges, s.name = net, tab if tab.ndim == 3 else tab[..., None], b, edges, name

    def send(s, h, i, v, u):
        w = s.tab[(s.net.T0 + h) % len(s.tab)]
        return np.full(len(i), s.b), w[i, bins_of(s.edges, v[:, 0])]

    def accepts(s, h, v, ln, code):
        return s.tab[(s.net.T0 + h) % len(s.tab)][:, bins_of(s.edges, v[:, 0])] == code[None]

    def length(s, Tt):
        return np.full((Tt, s.net.N), float(s.b))


class Hopping(Fixed):
    """Random code: a pseudorandom tag for each device and slot that the gateway can compute."""

    def __init__(s, net, b, Tt, seed):
        s.net, s.b, s.edges, s.name = net, b, None, 'hop'
        s.tab = np.random.default_rng(seed + 501).integers(0, 2 ** b, (Tt, net.N))[..., None]

    def send(s, h, i, v, u):
        return np.full(len(i), s.b), s.tab[h][i, 0]

    def accepts(s, h, v, ln, code):
        return s.tab[h] == code[None]


class Nested:
    """The first l bits of a nested code.  With several allowed lengths, the rule (10) and (11) of the device chooses l.
    crowd: density of the readings in the same slot ('together', the method), averaged over all slots ('average'), or constant ('none')."""

    def __init__(s, net, cm, tab, D, edges, allowed, target=None, a=None, tail=1.5, phases=True, offsets=1.0, crowd='together'):
        s.tail = tail
        s.net, s.tab, s.D, s.edges, s.allowed = net, tab, D, edges, np.asarray(allowed, np.int64)
        s.variable = len(allowed) > 1
        s.ph = cm.NP
        X = net.X[:net.T0]
        NB = 1 if edges is None else len(edges) + 1
        # density of the readings for each part of the day and range of the reading
        s.lcr = np.zeros((cm.NP, NB, net.Q))
        for z in range(1, net.Q):
            s.ez = np.quantile(X[..., z], np.linspace(0, 1, NB + 1)[1:-1]) if NB > 1 else np.zeros(0)
        ph_ = (net.tod[:net.T0] * cm.NP) // net.P; ts_ = np.linspace(net.P, net.T0 - 1, min(1500, net.T0 - net.P)).astype(int)
        for z in range(net.Q):
            h = np.median(net.S[:, z]) + net.q[z]                    # window of one typical change
            num = np.zeros((cm.NP, NB)); cnt = np.zeros((cm.NP, NB))
            for t in ts_:                                            # other readings near each reading of the same slot
                x = np.sort(X[t, :, z]); c = (np.searchsorted(x, x + h, side='right') - np.searchsorted(x, x - h, side='left') - 1) / (2 * h)
                k = bins_of(edges, x) if z == 0 else np.searchsorted(s.ez, x, side='right')
                np.add.at(num[ph_[t]], k, c); np.add.at(cnt[ph_[t]], k, 1)
            m = num.sum() / cnt.sum()
            if crowd == 'none': r = np.full_like(num, m)
            else: r = (num + 30 * m) / (cnt + 30)
            s.lcr[:, :, z] = np.log2(np.maximum(r, 1e-9)) - (np.log2(net.N) if z > 0 else 0)
        if crowd == 'average':
            for p in range(cm.NP):
                for z in range(net.Q):
                    x = X[(net.tod[:net.T0] * cm.NP) // net.P == p][..., z].ravel()
                    e = np.r_[np.quantile(X[..., z], .002), (edges if z == 0 and edges is not None else []), np.quantile(X[..., z], .998)]
                    if z > 0 or edges is None: e = np.quantile(X[..., z], np.linspace(.002, .998, NB + 1))
                    w = np.maximum(np.diff(e), net.q[z]); c = np.histogram(x, np.r_[-np.inf, e[1:-1], np.inf])[0] / len(x) * net.N
                    s.lcr[p, :, z] = np.log2(np.maximum(c / w, 1e-9)) - (np.log2(net.N) if z > 0 else 0)
                    if z > 0: s.ez = e[1:-1] if z == 1 else s.ez
        dv = np.abs(np.diff(X, axis=0) - net.prof[net.tod[1:net.T0]]); ph = (net.tod[1:net.T0] * cm.NP) // net.P
        s.S = np.stack([(dv[ph == p].mean(0) if phases else dv.mean(0)) + .3 * net.q for p in range(cm.NP)])     # usual deviation for each part of the day
        s.a = np.zeros(net.N); base = np.zeros(net.N)
        if offsets > 0:
            y = []
            for k, t in enumerate(cm.ts[::max(1, len(cm.ts) // 200)]):
                k = np.searchsorted(cm.ts, t); LL = cm.loglik(k); d = np.diag(LL); D_ = np.clip(d[:, None] + d[None] - LL - LL.T, -40, 40)
                w = 1 / (1 + np.exp(D_)); np.fill_diagonal(w, 0); lc = s._lc(t, cm.V[k]); hb = net.prof[net.tod[t]]; sc = s.S[(net.tod[t] * s.ph) // net.P]
                y.append(np.log2(w.sum(1) + .02) - np.array([core.rivals(cm.U[k, i], cm.V[k, i], hb[i], sc[i], lc[i], tail) for i in range(net.N)]))
            base = offsets * np.mean(y, 0); base -= base.mean(); s.base = base
        if a is not None: s.a[:] = a + base
        elif s.variable:
            ts = cm.ts; lo, hi = -14.0, 14.0
            for _ in range(30):
                m = (lo + hi) / 2; s.a[:] = m + base
                L = np.mean([s._len(t, cm.V[k], cm.U[k]).mean() for k, t in enumerate(ts)])
                if L > target: hi = m
                else: lo = m
            s.a[:] = lo + base

    def _lc(s, t, v):
        p = (s.net.tod[t] * s.ph) // s.net.P
        x = s.lcr[p, bins_of(s.edges, v[:, 0]), 0].copy()
        for z in range(1, s.net.Q): x += s.lcr[p, np.clip(np.searchsorted(s.ez, v[:, z], side='right'), 0, s.lcr.shape[1] - 1), z]
        return x

    def _len(s, t, v, u, i=None):
        i = np.arange(s.net.N) if i is None else i
        return core.tag_lengths(v, u, s.net.prof[s.net.tod[t]][i], s.S[(s.net.tod[t] * s.ph) // s.net.P][i], s._lc(t, v), s.a[i], s.allowed, s.tail)

    def send(s, h, i, v, u):
        t = s.net.T0 + h
        ln = s._len(t, v, u, i)
        return ln, s.tab[t % len(s.tab)][i, bins_of(s.edges, v[:, 0])] >> (s.D - ln)

    def accepts(s, h, v, ln, code):
        t = s.net.T0 + h; b = bins_of(s.edges, v[:, 0]); w = s.tab[t % len(s.tab)][:, b]
        return (w >> (s.D - ln)[None]) == code[None]

    def evidence(s, TR, h, cand, nc, V, ln, cv, ncv, tw):
        t = s.net.T0 + h
        core.length_evidence(TR, cand, nc, V, ln, cv, ncv, s.net.prof[s.net.tod[t]], s.S[(s.net.tod[t] * s.ph) // s.net.P], s._lc(t, V), s.a, s.allowed, tw, 0.02, s.tail)

    def meet(s, bits, lost):
        """Sets the threshold by bisection such that the received messages of the period of operation have the given average length."""
        lo, hi = -20.0, 20.0; b0 = s.a - s.a[0] + getattr(s, 'base', np.zeros(1))[0]
        for _ in range(34):
            m = (lo + hi) / 2; s.a = b0 + m
            if s.length(len(lost))[~lost].mean() > bits: hi = m
            else: lo = m
        s.a = b0 + lo; return s

    def length(s, Tt):
        X, T0 = s.net.X, s.net.T0
        return np.stack([s._len(T0 + h, X[T0 + h], X[T0 + h - 1]) for h in range(Tt)]).astype(float)


def nested_table(kap, P, N, seed=0, memory=True, L=None, eta=8.0, decay=0.75, D=None):
    L = L or min(P, 48); D = D or int(np.ceil(np.log2(N))); NP = kap.shape[0]
    ph = ((np.arange(L) * NP) // L) if L == P else np.zeros(L, int)
    K = kap if L == P else kap.mean(0, keepdims=True)
    return core.paint_tree(K.astype(np.float32), ph.astype(np.int64), D, L, eta, decay, seed, 6, memory), D


class Sparse:
    """Choice of the messages with an address.  'periodic': at regular intervals; 'surprise': after unusual changes (event-triggered address)."""
    variable = False

    def __init__(s, net, bits, Tt, kind='periodic'):
        s.net = net; s.D = int(np.ceil(np.log2(net.N))); share = min(1.0, bits / s.D); N = net.N
        if kind == 'periodic':
            ph = np.arange(N) / N; k = np.arange(Tt)[:, None]
            s.on = np.floor((k + 1) * share + ph) - np.floor(k * share + ph) > 0
        else:
            f = lambda t: (np.abs(net.X[t] - net.X[t - 1] - net.prof[net.tod[t]]) / net.S).max(-1)
            c = np.stack([f(t) for t in range(net.T0 - min(net.T0 - 1, 30 * net.P), net.T0)]); th = np.quantile(c, 1 - share, axis=0)
            Z = np.stack([f(net.T0 + h) for h in range(Tt)]) / np.maximum(th, 1e-9)
            # the threshold is the quantile that yields the given share
            s.on = Z >= np.quantile(Z, 1 - share) if share < 1 else np.ones((Tt, N), bool)

    def send(s, h, i, v, u):
        o = s.on[h, i]; return np.where(o, s.D, 0), np.where(o, i, 0)

    def accepts(s, h, v, ln, code):
        i = np.arange(s.net.N)[:, None]; return (ln[None] == 0) | (i == code[None])

    def length(s, Tt):
        return s.on[:Tt] * float(s.D)


def spatial(net, b, seed=0):
    """Correlation reuse: constant tags from a coloring of the graph of correlated readings."""
    X = net.X[:net.T0, :, 0]; C = np.nan_to_num(np.corrcoef(X.T)); W = np.clip(C, 0, None) ** 4; np.fill_diagonal(W, 0)
    c, _ = core.paint(W.astype(np.float64), 2 ** b, seed, 12, 4)
    return Fixed(net, c[None, :, None], b, None, 'spatial')


def static(net, b, seed=0, kind='random'):
    c = np.arange(net.N) % 2 ** b if kind == 'truncated' else np.random.default_rng(seed + 77).integers(0, 2 ** b, net.N)
    return Fixed(net, c[None, :, None], b, None, kind)
