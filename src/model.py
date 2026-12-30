"""Prediction model of the next reading, confusion graph, and chain decoder of the gateway."""
import numpy as np, torch, torch.nn as nn
from scipy.optimize import linear_sum_assignment as lsa
import core

EPS1 = 0.9           # recovery weight: 0.005 + 0.9 (1 - confidence)
EPS = 0.005
G = 3                # longest gap in slots, 6 for loss rates of 10 % and more
C = 3                # logistic components
torch.set_num_threads(1)


class Net:
    """A sensor network after the installation period.  X[T, N, Q] rounded readings, T0 slots of installation, P slots per day, q resolution."""

    def __init__(s, X, T0, P, q, week=None):
        s.X = X if X.ndim == 3 else X[..., None]
        s.T0, s.P, s.q = T0, P, np.atleast_1d(np.asarray(q, float))
        s.T, s.N, s.Q = s.X.shape
        s.week = week                                   # weekday of each slot, or None
        A = s.X[:T0]
        d = np.abs(np.diff(A, axis=0))
        s.S = np.maximum(d.mean(0), 0.3 * s.q[None]) + 0.3 * s.q[None]       # [N, Q] S_i of the article
        s.hq = s.q[None] / 2 / s.S
        rng = A.max(0) - A.min(0)
        s.floor = np.minimum(1.0, s.q[None] / (rng + 10 * s.S))
        s.tod = np.arange(s.T) % P
        s.trend = (A[-1] - A[0]) / (T0 - 1)             # zero for ordinary quantities, the mean rate for cumulative readings
        s.cum = np.array([np.mean(np.diff(A[..., z], axis=0) >= 0) > 0.999 for z in range(s.Q)])
        s.trend = s.trend * s.cum[None]
        s.prof = np.stack([(np.diff(A, axis=0)[(s.tod[1:T0] == k)]).mean(0) for k in range(P)])   # usual change into slot k
        lv = np.stack([A[s.tod[:T0] == k].mean(0) for k in range(P)])
        s.lvl = lv                                      # usual level in slot k
        sd = np.stack([A[s.tod[:T0] == k].std(0) for k in range(P)])
        s.lsd = np.maximum(1.3 * sd, 2 * s.S[None]) + s.q[None]

        # what the readings of a slot tell without their senders: mean and quantiles
        s.qg = np.linspace(0, 1, 65)
        s.MT = np.full((s.T, s.Q), np.nan); s.QT = np.full((s.T, 65, s.Q), np.nan)
        rg = np.random.default_rng(12345)
        for t in range(T0): s.hear(t, A[t][rg.random(s.N) > 0.05])
        rk = (np.argsort(np.argsort(A, 1), 1) + 0.5) / s.N
        s.rank = np.stack([rk[s.tod[:T0] == k].mean(0) for k in range(P)])
        AL = np.stack([s.anon_level(t) for t in range(T0)])
        ra = np.abs(A - AL)[P:].mean(0)
        cs = np.cumsum(np.concatenate([np.zeros((1,) + A.shape[1:]), A]), 0); w = min(P, 48)
        rc = np.stack([(cs[t] - cs[t - w]) / w for t in range(w + 1, T0)]) + (lv - lv.mean(0))[s.tod[w + 1:T0]]
        s.by_rank = (ra < np.abs(A[w + 1:] - rc)[P:].mean(0)) & ~s.cum[None]
        off = A - AL; s.rsd = np.maximum(1.3 * np.stack([off[s.tod[:T0] == k].std(0) for k in range(P)]), 2 * s.S[None]) + s.q[None]
        s.roff = np.stack([off[s.tod[:T0] == k].mean(0) for k in range(P)])
        s.use_rel = (s.rsd.mean(0) < s.lsd.mean(0)) & ~s.cum[None]

    def hear(s, t, V):
        s.MT[t] = V.mean(0); s.QT[t] = np.quantile(V, s.qg, axis=0)

    def anon_level(s, t):
        r = s.rank[s.tod[t]]
        return np.stack([np.interp(r[:, z], s.qg, s.QT[t, :, z]) for z in range(s.Q)], 1)

    def usual(s, t, V):
        """Distribution f_i of the usual readings at this time of day for each received value [N, M, Q]."""
        k = s.tod[t]
        c = np.where(s.use_rel, s.anon_level(t) + s.roff[k], s.lvl[k]); sd = np.where(s.use_rel, s.rsd[k], s.lsd[k])
        r = (V[None] - c[:, None]) / sd[:, None]
        f = 0.7 * np.exp(-0.5 * r ** 2) / (2.507 * sd[:, None]) + 0.3 / (np.pi * sd[:, None] * (1 + r ** 2))
        f = np.minimum(f * s.q, 1.0)
        if s.cum.any(): f = np.where(s.cum[None, None], s.floor[:, None], f)
        return f


def level_ref(net, H, t, g):
    """Level that is expected from the daily course in slot t, seen from slot t - g."""
    P = net.P
    k = t % P
    recent = H[t - g - min(P, 48) + 1:t - g + 1].mean(0) if min(P, 48) > 1 else H[t - g]
    base = net.lvl[k] - net.lvl.mean(0)
    lev = np.where(net.by_rank, net.anon_level(t), recent + base)
    if net.cum.any():
        z = net.cum
        lev[:, z] = H[t - g][:, z] + g * net.trend[:, z]
    return lev


def feats(net, H, CF, t, g, fac=None, fc=None):
    """Inputs of the prediction model for all sensors in slot t after a gap of g slots. H: past readings, CF: confidence in the assignments."""
    P, S = net.P, net.S
    k = net.tod[t]
    clip = lambda x: np.clip(x, -8, 8)
    pr = sum(net.prof[(k - a) % P] for a in range(g)) / S
    yd = (H[t - P] - H[t - P - g]) / S
    wk = (H[t - 7 * P] - H[t - 7 * P - g]) / S if t - 7 * P - g >= 0 else yd
    mo = (H[t - g] - H[t - g - 1]) / S
    dev = (level_ref(net, H, t, g) - H[t - g]) / S
    dy = (H[t - g] - H[t - g - (P - g)]) / S            # change since the same slot yesterday
    N, Q = net.N, net.Q
    one = np.ones((N, 1))
    a = 2 * np.pi * k / P
    wd = 0.0 if net.week is None else float(net.week[t] >= 5)
    al = (net.anon_level(t) - H[t - g]) / S             # level at the usual rank
    ms = (net.MT[t] - net.MT[t - g])[None] / S          # change of the network mean
    f0 = np.zeros((N, Q)) if fac is None else fac
    c0 = np.zeros((N, 1)) if fc is None else fc
    return np.concatenate([clip(pr), clip(yd), clip(wk), clip(mo), clip(dev), clip(dy), clip(al), clip(ms), clip(f0), c0,
                           CF[t - g][:, None], CF[t - g - 1][:, None],
                           one * np.sin(a), one * np.cos(a), one * np.sin(2 * a), one * np.cos(2 * a), one * wd,
                           one * (g == 2), one * (g >= 3)], 1)


class StepNet(nn.Module):
    def __init__(s, F, N, Q, h=64, e=8):
        super().__init__()
        s.Q = Q
        s.e = nn.Embedding(N, e)
        nn.init.normal_(s.e.weight, std=0.1)
        s.n = nn.Sequential(nn.Linear(F + e, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        s.o = nn.Linear(h, Q * (3 * C + 1))
        nn.init.zeros_(s.o.weight)
        with torch.no_grad():
            b = torch.zeros(Q, 3 * C + 1)
            b[:, C:2 * C] = torch.tensor([0.0, -0.1, 0.1])
            b[:, 2 * C:3 * C] = torch.tensor([-1.6, -0.5, 0.8])
            b[:, 3 * C] = -3.0
            s.o.bias.copy_(b.reshape(-1))

    def forward(s, x, i):
        y = s.o(s.n(torch.cat([x, s.e(i)], -1))).reshape(*x.shape[:-1], s.Q, 3 * C + 1)
        w = torch.softmax(y[..., :C], -1)
        mu = y[..., C:2 * C]
        sc = torch.exp(y[..., 2 * C:3 * C].clamp(-7, 4)) + 1e-3
        return w, mu, sc, torch.sigmoid(y[..., 3 * C:])


def mix_nll(o, d, dev, hq, floor):
    """Loss of the prediction model.  d: true change / S, dev: (level - previous reading) / S."""
    w, mu, sc, rho = o
    r = d[..., None] - rho * dev[..., None] - mu
    p = (w * (torch.sigmoid((r + hq[..., None]) / sc) - torch.sigmoid((r - hq[..., None]) / sc))).sum(-1)
    return -torch.log((1 - EPS) * p.clamp(min=0) + EPS * floor).sum(-1)


class StepModel:
    """Prediction model: distribution of the next reading of each sensor (5), and the factor model of the shared change."""

    def __init__(s, net, seed=0, steps=1500, h=64, rank=None, batch=4096, verbose=False):
        s.net = net
        N, Q, T0, P = net.N, net.Q, net.T0, net.P
        H = net.X[:T0]
        CF = np.ones((T0, N))
        t_lo = P + G + 2
        ts = np.arange(t_lo, T0)
        rg = np.random.default_rng(seed)
        torch.manual_seed(seed)
        sub = ts if len(ts) * N < 400000 else np.sort(rg.choice(ts, max(200, 400000 // N), replace=False))
        s.sub = sub
        FT = {g: np.stack([feats(net, H, CF, t, g) for t in sub]).astype(np.float32) for g in range(1, G + 1)}
        DV = {g: np.stack([(level_ref(net, H, t, g) - H[t - g]) / net.S for t in sub]).astype(np.float32) for g in range(1, G + 1)}
        D = {g: ((H[sub] - H[sub - g]) / net.S[None]).astype(np.float32) for g in range(1, G + 1)}
        s.F = FT[1].shape[2]
        s.ifac = 8 * Q                                  # position of the inputs for the shared change
        s.hq = torch.tensor(np.broadcast_to(net.hq, (N, Q)).copy(), dtype=torch.float32)
        s.fl = torch.tensor(net.floor, dtype=torch.float32)
        I = torch.arange(N)

        def fit(steps, FAC=None):
            m = StepNet(s.F, N, Q, h)
            op = torch.optim.AdamW(m.parameters(), 4e-3, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.OneCycleLR(op, 8e-3, total_steps=steps, pct_start=0.15)
            nt = max(1, batch // N)
            cut = len(sub)
            for it in range(steps):
                g = 1 if rg.random() < 0.75 else int(rg.integers(2, G + 1))
                b = rg.integers(0, cut, nt)
                x = torch.tensor(FT[g][b])
                if FAC is not None and g == 1:
                    f, c = FAC(b, rg)
                    x[..., s.ifac:s.ifac + Q] = torch.tensor(f, dtype=torch.float32).clamp(-8, 8)
                    x[..., s.ifac + Q] = torch.tensor(c[..., 0], dtype=torch.float32)
                bad = torch.tensor(rg.random((nt, N, 1)) < 0.06)
                nz = torch.tensor(rg.normal(size=(nt, N, x.shape[-1] - 0)), dtype=torch.float32)
                x[..., Q:s.ifac] = torch.where(bad, x[..., Q:s.ifac] + 2.0 * nz[..., Q:s.ifac], x[..., Q:s.ifac])
                x[..., s.ifac + Q + 1:s.ifac + Q + 2] = torch.where(bad, torch.rand(nt, N, 1), x[..., s.ifac + Q + 1:s.ifac + Q + 2])
                l = mix_nll(m(x, I.expand(nt, -1)), torch.tensor(D[g][b]), torch.tensor(DV[g][b]), s.hq, s.fl)
                l = l.clamp(max=20).mean()
                op.zero_grad(); l.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                op.step(); sch.step()
            return m.eval()

        s.m = fit(max(500, steps // 2))
        # factor model of the shared change
        M0 = s._mean(FT[1], DV[1])
        E = np.clip(D[1] - M0, -10, 10).reshape(len(sub), N * Q)
        r = rank if rank is not None else int(min(8, max(2, N * Q // 8)))
        U, Sv, Vt = np.linalg.svd(E - 0 * E.mean(0), full_matrices=False)
        B = (Vt[:r].T * Sv[:r] / np.sqrt(len(sub)))
        for _ in range(8):                              # expectation maximization
            Dg = np.maximum((E ** 2).mean(0) - (B ** 2).sum(1), 0.05 * (E ** 2).mean(0) + 1e-3)
            A = np.linalg.inv(np.eye(r) + (B.T / Dg) @ B)
            Z = E @ (B / Dg[:, None]) @ A
            B = np.linalg.solve(Z.T @ Z / len(sub) + A, Z.T @ E / len(sub)).T
        s.B, s.Dg, s.r = B, Dg, r

        def FAC(b, rg):
            u = rg.random()
            nt = len(b)
            if u < 0.2:
                return np.zeros((nt, N, Q)), np.zeros((nt, N, 1))
            keep = rg.random((nt, 1))
            W = np.where(rg.random((nt, N)) < 0.3 + 0.7 * keep, 1.0, rg.random((nt, N)) ** 2)
            e = E[b].reshape(nt, N, Q)
            wrong = rg.random((nt, N, 1)) > W[..., None]
            e = np.where(wrong, e * 0.3 + rg.normal(size=e.shape), e)
            fs, cs = zip(*[s.shared(e[j], W[j]) for j in range(nt)])
            return np.stack(fs), np.stack(cs)
        s.m = fit(steps, FAC)
        s.E0 = E.reshape(len(sub), N, Q)

    @torch.no_grad()
    def par(s, x):
        return _pack(s.m(torch.tensor(x, dtype=torch.float32), torch.arange(s.net.N)))

    @torch.no_grad()
    def _mean(s, F_, DV_):
        out = []
        for j in range(0, len(F_), 256):
            x = torch.tensor(F_[j:j + 256])
            w, mu, sc, rho = s.m(x, torch.arange(s.net.N).expand(len(x), -1))
            dv = torch.tensor(DV_[j:j + 256])
            core_ = (w * mu * (sc < 3.0)).sum(-1) / (w * (sc < 3.0)).sum(-1).clamp(min=0.05)
            out.append((core_ + rho[..., 0] * dv).numpy())
        return np.concatenate(out)

    def mean1(s, x, dv):
        return s._mean(x[None].astype(np.float32), dv[None].astype(np.float32))[0]

    def shared(s, e, w):
        """Shared change of each sensor from the deviations e[N, Q] of all others with confidence w[N]."""
        N, Q, r = s.net.N, s.net.Q, s.r
        ee = np.clip(e, -6, 6).reshape(-1)
        ww = np.repeat(np.clip(w, 0, 1), Q) / s.Dg
        Bw = s.B * ww[:, None]
        A = np.eye(r) + s.B.T @ Bw
        Ai = np.linalg.inv(A)
        b = Bw.T @ ee
        # the contribution of the sensor itself is removed in closed form
        f = Ai @ b
        BA = s.B @ Ai
        h = (BA * s.B).sum(1) * ww
        pred = s.B @ f
        loo = (pred - h * ee) / np.maximum(1 - h, 0.05)
        var = (BA * s.B).sum(1) / np.maximum(1 - h, 0.05)
        full = (s.B ** 2).sum(1)
        c = 1 - (var / (full + 1e-9)).reshape(N, Q).mean(1, keepdims=True)
        return loo.reshape(N, Q), np.clip(c, 0, 1)


def _pack(o):
    w, mu, sc, rho = o
    return torch.cat([w, mu, sc, rho], -1).detach().numpy().astype(np.float64)


class Commission:
    """What the gateway computes from the installation period, in which all senders are known."""

    def __init__(s, net, sm, n_ref=360, seed=0):
        s.net, s.sm = net, sm
        rg = np.random.default_rng(seed + 11)
        ts = sm.sub[-min(len(sm.sub), max(n_ref, 14 * net.P if net.P <= 24 else 7 * net.P)):]
        if len(ts) > n_ref:
            ts = np.sort(rg.choice(ts, n_ref, replace=False))
        s.ts = ts
        H = net.X[:net.T0]
        CF = np.ones((net.T0, net.N))
        s.par, s.lev = [], []
        for t in ts:
            x = feats(net, H, CF, t, 1)
            dv = (level_ref(net, H, t, 1) - H[t - 1]) / net.S
            e = (H[t] - H[t - 1]) / net.S - sm.mean1(x, dv)
            f, c = sm.shared(e, np.ones(net.N))
            x = feats(net, H, CF, t, 1, f, c)
            s.par.append(sm.par(x)); s.lev.append(level_ref(net, H, t, 1))
        s.par, s.lev = np.stack(s.par), np.stack(s.lev)
        s.U = H[ts - 1]; s.V = H[ts]

    def loglik(s, tt):
        n = s.net
        return core.loglik_matrix(s.U[tt], s.V[tt], s.lev[tt], n.S, s.par[tt], n.hq, EPS, n.usual(s.ts[tt], s.V[tt]))

    def confusion(s, NP=4, edges=None, skip=None):
        n = s.net
        NP = min(NP, n.P)
        ph = (n.tod[s.ts] * NP) // n.P
        bins, NB = binning(s.V, edges)
        sk = np.zeros((len(s.ts), n.N), bool) if skip is None else skip
        K = core.swap_rate(s.V, s.ts, ph.astype(np.int64), NP, bins, NB, s.U, s.par, s.lev, n.S, n.hq, EPS, n.floor, sk)
        s.kap, s.NP, s.NB = K, NP, NB
        return K


def binning(V, edges):
    if edges is None:
        return np.zeros(V.shape[:2], np.int64), 1
    return np.clip(np.searchsorted(edges, V[..., 0], side='right'), 0, len(edges)).astype(np.int64), len(edges) + 1


def decode(net, sm, tag, lost, lag=12, Kmax=16, rounds=2, outer=3, inner=4, ploss=0.05, order_seed=0,
           shared=True, T1=None, exclude=True, use_length=True):
    """Runs the gateway in the period of operation.
    tag: object with send(h, senders, values, previous) -> (length, code) and accepts(h, values, length, code) -> [N, M] mask
    lost[h, i]: message lost
    Returns now[h, i] (immediate decision) and settled[h, i] (decision after 12 further slots): index of the sensor whose message was
    assigned to sensor i (-1: none).  The indices serve only to compute the accuracy and are not known to the decoder."""
    N, Q, T0 = net.N, net.Q, net.T0
    Tt = (net.T if T1 is None else T1) - T0
    X = net.X
    rg = np.random.default_rng(order_seed)
    W = lag + 1 + G
    H = X.copy(); H[T0:] = np.nan
    CF = np.ones((net.T, N))
    K = Kmax
    TR = np.zeros((W, G, N, K, K))
    cand = np.zeros((W, N, K), np.int64); nc = np.zeros((W, N), np.int64); nm = np.zeros(W, np.int64)
    bm = np.ones((W, N, K)); al = np.zeros((W, N, K)); po = np.zeros((W, N, K)); pm = np.zeros((W, N))
    pin = np.zeros((W, N), np.int64); scale = np.ones((W, N)); CV = np.zeros((W, N, K, Q)); Vr = np.zeros((W, N, Q))
    src = -np.ones((W, N), np.int64)
    ring = lambda t: t % W
    for t in range(T0 - W + 1, T0):
        r = ring(t); nc[r] = 1; CV[r, :, 0] = X[t]; al[r, :, 0] = 1.0; po[r, :, 0] = 1.0; cand[r, :, 0] = np.arange(N); src[r] = np.arange(N); Vr[r] = X[t]; pin[r] = 1; nm[r] = N; TR[r, :, :, 0, 0] = 1.0
    now = -np.ones((Tt, N), np.int64); settled = -np.ones((Tt, N), np.int64); conf = np.zeros((Tt, N)); xhat = np.zeros((Tt, N, Q))
    par = np.zeros((G, N, Q, 3 * C + 1)); lev = np.zeros((G, N, Q))
    for h in range(Tt):
        t = T0 + h; r = ring(t)
        alive = ~lost[h]
        perm = rg.permutation(np.flatnonzero(alive)); M = len(perm); nm[r] = M
        V = X[t, perm]
        src[r] = -1; src[r, :M] = perm; Vr[r, :M] = V
        net.hear(t, V)
        ln, code = tag.send(h, perm, V, X[t - 1, perm])
        ok = tag.accepts(h, V, ln, code)                 # sensors whose code agrees with the received bits
        full = (ok.sum(0) == 1) & ok[perm, np.arange(M)] # only one sensor can have sent it
        ok[:, full] = False
        own = np.zeros(N, bool); own[perm[full]] = True
        ok[own] = False
        # prediction model without the shared change
        ps, x1 = [], None
        for g in range(1, G + 1):
            x = feats(net, H, CF, t, g)
            lev[g - 1] = level_ref(net, H, t, g)
            par[g - 1] = sm.par(x)
            if g == 1: x1 = x
        # keep at most K candidates
        S = net.S
        FL = net.usual(t, V)
        ev = np.stack([EPS + EPS1 * (1 - CF[t - g]) for g in range(1, G + 1)])
        shift = sm.mean1(x1, (lev[0] - H[t - 1]) / S)
        p1 = np.where(np.arange(K)[None] < nc[ring(t - 1)][:, None], po[ring(t - 1)], 0)
        top = np.argsort(-p1, 1)[:, :3]                  # distance to the three most probable previous readings
        z = np.zeros((N, M))
        for j in range(3):
            w = p1[np.arange(N), top[:, j]]; c0 = CV[ring(t - 1)][np.arange(N), top[:, j]]
            rr = (V[None] - c0[:, None]) / S[:, None] - shift[:, None]
            z += w[:, None] * (1 / (1 + rr ** 2)).prod(2)
        w = 1 - p1.sum(1); rr = (V[None] - H[t - 1][:, None]) / S[:, None] - shift[:, None]
        z += (np.clip(w, 0, 1) + 1e-3)[:, None] * (1 / (1 + rr ** 2)).prod(2) + EPS * FL.prod(2) / FL.prod(2).max(1, keepdims=True)
        z = np.where(ok, -z, np.inf)
        cnt = np.minimum(ok.sum(1), K)
        idx = np.argpartition(z, min(K, M) - 1, axis=1)[:, :min(K, M)] if M > K else np.argsort(z, 1)
        nc[r] = cnt
        for i in range(N):
            if cnt[i] == 0: continue
            c_ = idx[i][np.isfinite(z[i, idx[i]])]
            nc[r, i] = len(c_); cand[r, i, :len(c_)] = c_; CV[r, i, :len(c_)] = V[c_]
        pin[r] = 0
        for m in np.flatnonzero(full):
            i = perm[m]; nc[r, i] = 1; cand[r, i, 0] = m; CV[r, i, 0] = V[m]; pin[r, i] = 1
        bm[r] = 1.0
        order = np.array([ring(a) for a in range(t - W + 1, t + 1)], np.int64)
        cv = np.stack([CV[ring(t - g)] for g in range(1, G + 1)]); ncv = np.stack([nc[ring(t - g)] for g in range(1, G + 1)])
        for rd in range(rounds if shared else 1):
            if rd > 0:
                e = (H[t] - H[t - 1]) / S - sm.mean1(x1, (lev[0] - H[t - 1]) / S)
                f, c = sm.shared(np.nan_to_num(e), CF[t] * CF[t - 1])
                x = feats(net, H, CF, t, 1, f, c)
                par[0] = sm.par(x)
            core.fill_transitions(TR, t, cand[r], nc[r], Vr[r], par, lev, S, net.hq, ev, FL, cv, ncv, G, r)
            if use_length and tag.variable:
                tag.evidence(TR, h, cand[r], nc[r], V, ln, cv, ncv, r)
            sc = np.full(N, 1e-300)
            mx = TR[r, 0].max(1)
            np.maximum.at(sc, cand[r][np.arange(K)[None] < nc[r][:, None]], mx[np.arange(K)[None] < nc[r][:, None]])
            scale[r] = np.maximum(sc, 1e-12)
            if rd == 0:
                core.renorm(al, bm, nc, order, G)
            core.window_bp(TR, cand, nc, nm, bm, al, po, pm, order, G, ploss, outer, inner if exclude else 0, pin, scale)
            # past readings as averages over the candidates, weighted by their beliefs
            for a in [t] + list(range(max(T0, t - lag), t)):
                q = ring(a)
                mk = np.arange(K)[None] < nc[q][:, None]
                p = np.where(mk, po[q], 0)
                CF[a] = p.max(1)
                mean = (p[..., None] * CV[q]).sum(1)
                miss = 1 - p.sum(1)
                if a == t:
                    base = H[t - 1] + S * sm.mean1(x1, (lev[0] - H[t - 1]) / S)
                    base = np.clip(base, H[t - 1] - 8 * S, H[t - 1] + 8 * S)
                    H[a] = mean + miss[:, None] * base
                else:
                    H[a] = mean + miss[:, None] * (H[a - 1] + (H[a + 1] - H[a - 1]) / 2)
        now[h] = credit(po[r], cand[r], nc[r], src[r], M)
        a = t - lag
        if a >= T0:
            q = ring(a); settled[a - T0] = credit(po[q], cand[q], nc[q], src[q], nm[q]); conf[a - T0] = CF[a]; xhat[a - T0] = H[a]
    for a in range(max(T0, T0 + Tt - lag), T0 + Tt):
        q = ring(a); settled[a - T0] = credit(po[q], cand[q], nc[q], src[q], nm[q]); conf[a - T0] = CF[a]; xhat[a - T0] = H[a]
    return dict(now=now, settled=settled, conf=conf, xhat=xhat)


def credit(po, cand, nc, src, M):
    """One-to-one assignment with the largest total log belief."""
    N, K = cand.shape
    out = -np.ones(N, np.int64)
    if M == 0: return out
    mk = np.arange(K)[None] < nc[:, None]
    L = np.full((N, M), -60.0)
    ii, kk = np.nonzero(mk)
    L[ii, cand[ii, kk]] = np.log(po[ii, kk] + 1e-26)
    best = L.argmax(1); has = L.max(1) > -59
    if has.sum() >= M and len(np.unique(best[has])) == has.sum() == M:
        out[has] = src[best[has]]
        return out
    a, b = lsa(-L)
    g = L[a, b] > -59
    out[a[g]] = src[b[g]]
    return out


def score(net, got, lost, T1=None):
    """Accuracy: share of the received messages that are assigned to a sensor with the same reading in this slot."""
    T0 = net.T0; Tt = len(got)
    X = net.X[T0:T0 + Tt]
    ok = np.zeros((Tt, net.N)); rec = ~lost[:Tt]
    for h in range(Tt):
        i = np.flatnonzero(got[h] >= 0); m = got[h, i]
        good = (np.abs(X[h, i] - X[h, m]) < net.q / 2).all(1)
        ok[h, m[good]] = 1                              # indexed by the message (its true sender)
    ok[~rec] = np.nan
    return np.nanmean(ok), ok
