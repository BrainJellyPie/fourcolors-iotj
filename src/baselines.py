"""Comparison methods: predictors and assignment rules with the same tags, losses, and installation data.
Compact implementations of the principles of the cited methods, written for this study (Section S-IV of the supplementary material)."""
import numpy as np, torch, torch.nn as nn, core
from scipy.optimize import linear_sum_assignment as lsa
from sklearn.linear_model import Ridge
from model import feats, level_ref, credit, StepNet, mix_nll, G


# ------------------------------------------------------------------ predictors: H, t -> mean, scale [N, Q]
class Predictors:
    def __init__(s, net, seed=0):
        s.net, s.seed = net, seed
        s.cache = {}

    def _al(s, e):
        return 1.3 * np.abs(e).mean(0) + 0.3 * s.net.q / s.net.S     # in units of S

    def last(s):
        n = s.net; H = n.X[:n.T0]
        sc = s._al((H[1:] - H[:-1] - n.trend) / n.S)
        return lambda H, t: (H[t - 1] + n.trend, sc * n.S)

    def _lin(s):
        n = s.net; P = n.P; H = n.X[:n.T0]; ts = np.arange(P + 3, n.T0)
        if len(ts) > 3000: ts = ts[-3000:]
        f = lambda H, t: np.stack([(H[t - 1] - H[t - 2]) / n.S, (H[t - 2] - H[t - 3]) / n.S, (H[t - P] - H[t - P - 1]) / n.S,
                                   n.prof[n.tod[t]] / n.S, (level_ref(n, H, t, 1) - H[t - 1]) / n.S], -1)
        F = np.stack([f(H, t) for t in ts]); Y = np.stack([(H[t] - H[t - 1]) / n.S for t in ts])
        return f, F, Y, ts

    def ar(s):
        if 'ar' not in s.cache:
            n = s.net; f, F, Y, ts = s._lin()
            W = np.stack([[Ridge(5.0).fit(np.clip(F[:, i, z], -8, 8), np.clip(Y[:, i, z], -8, 8)).coef_ for z in range(n.Q)] for i in range(n.N)])
            e = Y - (np.clip(F, -8, 8) * W[None]).sum(-1)
            sc = s._al(e)
            s.cache['ar'] = lambda H, t: (H[t - 1] + n.S * (np.clip(f(H, t), -8, 8) * W).sum(-1), sc * n.S)
        return s.cache['ar']

    def var(s):
        n = s.net; f, F, Y, ts = s._lin(); H = n.X[:n.T0]; P = n.P
        g = lambda H, t: np.concatenate([np.clip((H[t - 1] - H[t - 2]) / n.S, -8, 8).ravel(), np.clip((H[t - P] - H[t - P - 1]) / n.S, -8, 8).ravel(), (n.prof[n.tod[t]] / n.S).ravel()])
        A = np.stack([g(H, t) for t in ts]); B = np.clip(Y, -8, 8).reshape(len(ts), -1)
        m = Ridge(0.3 * len(ts)).fit(A, B); sc = s._al((B - m.predict(A)).reshape(Y.shape)) * 1.1
        return lambda H, t: (H[t - 1] + n.S * m.predict(g(H, t)[None])[0].reshape(n.N, n.Q), sc * n.S)

    def gbm(s):
        import lightgbm as lgb
        n = s.net; H = n.X[:n.T0]; f, F, Y, ts = s._lin(); CF = np.ones((n.T0, n.N))
        X = np.concatenate([np.concatenate([feats(n, H, CF, t, 1), np.arange(n.N)[:, None]], 1) for t in ts]); rg = np.random.default_rng(s.seed)
        k = rg.permutation(len(X))[:150000]; ms = []
        for z in range(n.Q):
            y = np.clip(Y[..., z], -8, 8).ravel()
            ms.append(lgb.LGBMRegressor(n_estimators=200, num_leaves=31, learning_rate=.07, n_jobs=1, verbose=-1, seed=s.seed).fit(X[k], y[k]).booster_)
        e = np.stack([Y[..., z] - ms[z].predict(X, num_threads=1).reshape(len(ts), n.N) for z in range(n.Q)], -1); sc = s._al(e)
        cf = np.ones((n.T, n.N))
        return lambda H, t: ((lambda x: (H[t - 1] + n.S * np.stack([m.predict(x, num_threads=1) for m in ms], -1), sc * n.S))(np.concatenate([feats(n, H, cf, t, 1), np.arange(n.N)[:, None]], 1)))

    def deep(s, kind, steps=900, L=48):
        """Neural forecasters trained on the installation period: next change of each sensor from the last L slots."""
        n = s.net; N, Q, P = n.N, n.Q, n.P; H = n.X[:n.T0]; torch.manual_seed(s.seed); rg = np.random.default_rng(s.seed)
        M = {'itransformer': ITransformer, 'patchtst': PatchTST, 'timemixer': TimeMixer}[kind](N, Q, L)
        op = torch.optim.AdamW(M.parameters(), 2e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(op, 3e-3, total_steps=steps)
        ts = np.arange(max(L, P) + 2, n.T0)

        def inp(H, t):                                   # [L, N, Q] relative to the last value, plus calendar
            w = (H[t - L:t] - H[t - 1]) / n.S - np.arange(-L + 1, 1)[:, None, None] * n.trend / n.S
            a = 2 * np.pi * n.tod[t] / P
            return np.clip(w / np.sqrt(8), -12, 12), np.array([np.sin(a), np.cos(a)])
        nb_ = max(2, min(24, 3000 // N))
        for it in range(steps):
            b = rg.choice(ts, nb_)
            xs, cs = zip(*[inp(H, t) for t in b]); x = torch.tensor(np.stack(xs), dtype=torch.float32); c = torch.tensor(np.stack(cs), dtype=torch.float32)
            if rg.random() < .5:
                bad = torch.tensor(rg.random((nb_, L, N, 1)) < .06); x = torch.where(bad, x + .5 * torch.randn_like(x), x)
            pr = torch.tensor(np.stack([n.prof[n.tod[t]] / n.S for t in b]), dtype=torch.float32)
            y = torch.tensor(np.stack([(H[t] - H[t - 1]) / n.S for t in b]), dtype=torch.float32)
            m, ls = M(x, c, pr); r = (y - m) * torch.exp(-ls)
            l = (ls + 2.5 * torch.log1p(r ** 2 / 4)).clamp(max=30).mean()
            op.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(M.parameters(), 1.); op.step(); sch.step()
        M.eval()

        @torch.no_grad()
        def f(H, t):
            x, c = inp(H, t); m, ls = M(torch.tensor(x[None], dtype=torch.float32), torch.tensor(c[None], dtype=torch.float32), torch.tensor(n.prof[n.tod[t]] / n.S, dtype=torch.float32)[None])
            return H[t - 1] + n.S * m[0].numpy(), n.S * (np.exp(ls[0].numpy()) + .3 * n.q / n.S)
        return f

    def neural(s, sm):
        """The prediction model of the method as a predictor for one slot, with mean and scale, without chains and without the shared change."""
        n = s.net; cf = np.ones((n.T, n.N))

        def f(H, t):
            x = feats(n, H, cf, t, 1); dv = (level_ref(n, H, t, 1) - H[t - 1]) / n.S; p = sm.par(x)
            w, mu, sc = p[..., :3], p[..., 3:6], p[..., 6:9]; m = sm.mean1(x, dv)
            return H[t - 1] + n.S * m, n.S * (np.where(w == w.max(-1, keepdims=True), sc, 0).max(-1) * 1.6 + .3 * n.q / n.S)
        return f


class Head(nn.Module):
    def __init__(s, d, Q): super().__init__(); s.o = nn.Linear(d, 2 * Q); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias); s.Q = Q; s.a = nn.Parameter(torch.ones(1) * .5)
    def forward(s, h, pr): y = s.o(h); return y[..., :s.Q] + s.a * pr, y[..., s.Q:].clamp(-5, 3)


class ITransformer(nn.Module):
    def __init__(s, N, Q, L, d=48):
        super().__init__(); s.i = nn.Linear(L * Q + 2, d); s.e = nn.Embedding(N, d); s.t = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 96, 0., batch_first=True, norm_first=True), 2, enable_nested_tensor=False); s.h = Head(d, Q)
    def forward(s, x, c, pr):
        B, L, N, Q = x.shape; z = x.permute(0, 2, 1, 3).reshape(B, N, L * Q); z = s.i(torch.cat([z, c[:, None].expand(B, N, 2)], -1)) + s.e.weight[None]; return s.h(s.t(z), pr)


class PatchTST(nn.Module):
    def __init__(s, N, Q, L, d=48, p=8):
        super().__init__(); s.p = p; s.i = nn.Linear(p * Q, d); s.pos = nn.Parameter(torch.randn(L // p, d) * .02); s.t = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 96, 0., batch_first=True, norm_first=True), 2, enable_nested_tensor=False); s.e = nn.Embedding(N, 8); s.m = nn.Sequential(nn.Linear(d * (L // p) + 10, 64), nn.SiLU()); s.h = Head(64, Q)
    def forward(s, x, c, pr):
        B, L, N, Q = x.shape; z = x.permute(0, 2, 1, 3).reshape(B * N, L // s.p, s.p * Q); z = s.t(s.i(z) + s.pos).reshape(B, N, -1); return s.h(s.m(torch.cat([z, c[:, None].expand(B, N, 2), s.e.weight[None].expand(B, -1, -1)], -1)), pr)


class TimeMixer(nn.Module):
    def __init__(s, N, Q, L, d=64):
        super().__init__(); s.f = nn.ModuleList([nn.Sequential(nn.Linear(L // k * Q, d), nn.GELU(), nn.Linear(d, d)) for k in (1, 2, 4)]); s.t = nn.ModuleList([nn.Linear(L // k * Q, d) for k in (1, 2, 4)]); s.mx = nn.Sequential(nn.Linear(3 * d + 10, d), nn.GELU(), nn.Linear(d, d), nn.GELU()); s.e = nn.Embedding(N, 8); s.h = Head(d, Q)
    def forward(s, x, c, pr):
        B, L, N, Q = x.shape; o = []; z = x.permute(0, 2, 3, 1)
        for k, f, t in zip((1, 2, 4), s.f, s.t):
            y = z if k == 1 else nn.functional.avg_pool1d(z.reshape(-1, 1, L), k).reshape(B, N, Q, L // k); tr = nn.functional.avg_pool1d(nn.functional.pad(y.reshape(-1, 1, L // k), (2, 2), mode='replicate'), 5, 1).reshape(y.shape); o.append(f((y - tr).reshape(B, N, -1)) + t(tr.reshape(B, N, -1)))
        return s.h(s.mx(torch.cat(o + [c[:, None].expand(B, N, 2), s.e.weight[None].expand(B, -1, -1)], -1)), pr)



# ------------------------------------------------------------------ association
def loglik(mu, sc, V, nu=4.0):
    r = (V[None] - mu[:, None]) / sc[:, None]
    return (-np.log(sc[:, None]) - (nu + 1) / 2 * np.log1p(r ** 2 / nu)).sum(-1)


def match(LL, ok, how='hungarian'):
    """LL [N, M], ok mask -> sensor -> message (or -1)."""
    N, M = LL.shape
    A = np.where(ok, np.maximum(LL, -200), -1000.0)
    out = -np.ones(N, int)
    if M == 0: return out
    if how == 'greedy':
        B = A.copy()
        for _ in range(min(N, M)):
            i, j = np.unravel_index(B.argmax(), B.shape)
            if B[i, j] <= -999: break
            out[i] = j; B[i] = -1000; B[:, j] = -1000
        return out
    a, b = lsa(-A); g = A[a, b] > -999; out[a[g]] = b[g]
    return out


def marginals(LL, ok, it=20, ploss=.05):
    P = np.where(ok, np.exp(np.clip(LL - np.where(ok, LL, -1e9).max(0, keepdims=True), -60, 0)), 0) / ploss
    v = np.ones_like(P)
    for _ in range(it):
        s = 1 + (P * v).sum(1, keepdims=True); m = P / np.maximum(s - P * v, 1); v = 1 / np.maximum(m.sum(0, keepdims=True) - m, 1e-9)
    b = P * v; return b / (1 + b.sum(1, keepdims=True))


def track(net, tag, lost, pred=None, how='hungarian', matcher=None, order_seed=0, soft=False, scorefun=None):
    """Assignment at the end of each slot.  soft: association probabilities by belief propagation (JPDA).  Returns the message assigned to each sensor."""
    N, T0 = net.N, net.T0; Tt = len(lost); X = net.X; H = X.copy(); H[T0:] = np.nan; rg = np.random.default_rng(order_seed)
    now = -np.ones((Tt, N), int)
    for h in range(Tt):
        t = T0 + h; perm = rg.permutation(np.flatnonzero(~lost[h])); M = len(perm); V = X[t, perm]; net.hear(t, V)
        ln, code = tag.send(h, perm, V, X[t - 1, perm]); ok = tag.accepts(h, V, ln, code); col = want = None
        if scorefun is not None:
            LL, mu = scorefun(H, t, V, ok, col, want)
        else:
            mu, sc = pred(H, t); LL = loglik(mu, sc, V)
        if soft:
            B = marginals(LL, ok); a = match(np.log(B + 1e-30), ok); H[t] = np.einsum('im,mq->iq', B, V) + (1 - B.sum(1, keepdims=True)) * mu
        else:
            a = match(LL, ok, how); g = a >= 0; H[t] = mu; H[t, g] = V[a[g]]
        H[t] = np.clip(H[t], H[t - 1] - 40 * net.S, H[t - 1] + 40 * net.S)
        g = a >= 0; now[h, g] = perm[a[g]]
    return now


def mht(net, tag, lost, pred, lag=12, beams=24, branch=6, order_seed=0):
    """Multiple hypothesis tracking: keeps the best histories, branches on swaps of pairs, and decides after 12 slots."""
    N, T0 = net.N, net.T0; Tt = len(lost); X = net.X; rg = np.random.default_rng(order_seed); Lb = max(net.P + 4, 52)
    hyp = [(0.0, X[T0 - Lb:T0].copy(), [])]
    now = -np.ones((Tt, N), int); settled = -np.ones((Tt, N), int); full = np.empty((T0 + 1,) + X.shape[1:])
    buf = X.copy()
    for h in range(Tt):
        t = T0 + h; perm = rg.permutation(np.flatnonzero(~lost[h])); M = len(perm); V = X[t, perm]; net.hear(t, V)
        ln, code = tag.send(h, perm, V, X[t - 1, perm]); ok = tag.accepts(h, V, ln, code); col = want = None
        new = []
        for c0, Hh, tr in hyp:
            buf[t - Lb:t] = Hh
            mu, sc = pred(buf, t); LL = loglik(mu, sc, V); a = match(LL, ok); g = np.flatnonzero(a >= 0)
            base = LL[g, a[g]].sum(); cands = [(base, a)]
            m = a[g]; D = LL[g][:, m]; okk = ok[g][:, m]; dg = np.diag(D); sw = D + D.T - dg[:, None] - dg[None]; sw = np.where(okk & okk.T, sw, -1e9); sw = np.triu(sw, 1) + np.tril(np.full_like(sw, -1e9))
            fl = np.argsort(-sw, axis=None)[:branch - 1]
            for f in fl:
                i, j = np.unravel_index(f, sw.shape)
                if sw[i, j] < -12: break
                b = a.copy(); b[g[i]], b[g[j]] = a[g[j]], a[g[i]]; cands.append((base + sw[i, j], b))
            for ll, b in cands:
                x = mu.copy(); gg = b >= 0; x[gg] = V[b[gg]]; s_ = -np.ones(N, int); s_[gg] = perm[b[gg]]
                new.append((c0 + ll, x, Hh, tr, s_))
        new.sort(key=lambda z: -z[0]); out = []; seen = set()
        for c0, x, Hh, tr, s_ in new:
            key = np.round(x / net.q).astype(np.int64).tobytes()
            if key in seen: continue
            seen.add(key); out.append((c0, np.concatenate([Hh[1:], x[None]]), (tr + [s_])[-(lag + 1):]))
            if len(out) == beams: break
        m0 = out[0][0]; hyp = [(c - m0, a, b) for c, a, b in out]
        now[h] = hyp[0][2][-1]
        if h >= lag: settled[h - lag] = hyp[0][2][0]
    for k in range(min(lag, Tt)):
        settled[Tt - lag + k] = hyp[0][2][-(lag - k)]
    return now, settled


# ------------------------------------------------------------------ learned matching, trained on the installation period with simulated random tags
def _sample(net, rg, sm, b_choices, extra_err=.1):
    n = net; t = int(rg.integers(n.P + 8, n.T0)); H = n.X
    keep = np.flatnonzero(rg.random(n.N) > .05); perm = rg.permutation(keep); k = 2 ** int(rg.choice(b_choices)); c = rg.integers(0, k, n.N)
    return t, perm, c, k


class SuperGlue(nn.Module):
    """Learned matching between sensors and received readings (SuperGlue; without layers: Sinkhorn)."""
    def __init__(s, F, N, Q, d=48, layers=2):
        super().__init__(); s.a = nn.Sequential(nn.Linear(F, d), nn.SiLU(), nn.Linear(d, d)); s.e = nn.Embedding(N, d); s.p = nn.Sequential(nn.Linear(2 * Q + 2, 48), nn.SiLU(), nn.Linear(48, 1)); s.q = nn.Sequential(nn.Linear(2 * Q + 2 + 2, 48), nn.SiLU(), nn.Linear(48, 1)); s.g = nn.Parameter(torch.tensor(1.)); s.layers = layers; s.sh = nn.Sequential(nn.Linear(d, 32), nn.SiLU(), nn.Linear(32, 2 * Q)); s.Q = Q; s.z = nn.Parameter(torch.tensor(-1.))
        nn.init.zeros_(s.sh[-1].weight); nn.init.zeros_(s.sh[-1].bias)
    def forward(s, x, d, ok):            # x [N,F] features, d [N,M,Q] (v - predicted) / S, ok [N,M]
        h = s.a(x) + s.e.weight; o = s.sh(h); mu, ls = o[..., :s.Q], o[..., s.Q:].clamp(-4, 3); r = (d - mu[:, None]) * torch.exp(-ls[:, None])
        f = torch.cat([r.clamp(-20, 20) / 4, torch.log1p(r.abs()), (-ls.sum(-1))[:, None, None].expand(-1, d.shape[1], 1), -torch.log1p(r ** 2 / 4).sum(-1, keepdim=True)], -1)
        S = 2.5 * f[..., -1] + f[..., -2] + s.p(f)[..., 0]; S = S.masked_fill(~ok, -1e4)
        for _ in range(s.layers):       # messages between competing pairs
            a = torch.logsumexp(S, 1, keepdim=True) - S; b = torch.logsumexp(S, 0, keepdim=True) - S
            S = (S + s.q(torch.cat([f, (a / 10).clamp(-5, 5)[..., None], (b / 10).clamp(-5, 5)[..., None]], -1))[..., 0]).masked_fill(~ok, -1e4)
        return S


def log_sinkhorn(S, bin_, it=15):
    N, M = S.shape; Z = torch.cat([S, bin_.expand(N, 1)], 1); v = torch.zeros(M + 1)
    for _ in range(it): u = -torch.logsumexp(Z + v[None], 1); v = torch.cat([-torch.logsumexp(Z[:, :M] + u[:, None], 0), torch.zeros(1)])
    return Z + u[:, None] + v[None]


def fit_matcher(net, sm, kind, seed=0, steps=1200, bits=(2, 3, 4)):
    n = net; torch.manual_seed(seed); rg = np.random.default_rng(seed); cf = np.ones((n.T, n.N)); F = feats(n, n.X[:n.T0], cf, n.P + 8, 1).shape[1]
    if kind == 'superglue': M = SuperGlue(F, n.N, n.Q)
    elif kind == 'gumbel': M = SuperGlue(F, n.N, n.Q, layers=0)
    else: M = TrackFormer(n.N, n.Q)
    op = torch.optim.AdamW(M.parameters(), 2e-3); sch = torch.optim.lr_scheduler.OneCycleLR(op, 3e-3, total_steps=steps); H0 = n.X[:n.T0]
    for it in range(steps):
        loss = 0
        for _ in range(2):
            t, perm, c, k = _sample(n, rg, sm, bits); V = n.X[t, perm]; ok = torch.tensor(c[:, None] == c[perm][None])
            H = H0
            if rg.random() < .7:                          # disturbed histories
                H = H0[t - n.P * 7 - 10 if t > n.P * 7 + 10 else 0:t].copy(); off = t - len(H); bad = rg.random((8, n.N, 1)) < rg.choice([.02, .1, .25]); H[-8:] = np.where(bad, H[-8:] + rg.normal(size=(8, n.N, n.Q)) * n.S * 2.5, H[-8:]); HH = np.empty_like(H0[:t]); HH[:] = H0[:t]; HH[off:] = H; H = HH
            lab = torch.full((n.N,), len(perm)); lab[perm] = torch.arange(len(perm))
            if kind == 'mt3':
                S = M(n, H, t, V, ok)
            else:
                x = feats(n, H, cf, t, 1); d = (V[None] - H[t - 1][:, None]) / n.S[:, None]; S = M(torch.tensor(x, dtype=torch.float32), torch.tensor(d, dtype=torch.float32), ok)
            if kind == 'gumbel': S = S + .5 * -torch.log(-torch.log(torch.rand_like(S) + 1e-9) + 1e-9)
            Z = log_sinkhorn(S, M.z.reshape(1, 1)); loss = loss - Z[torch.arange(n.N), lab].clamp(min=-30).mean()
        op.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(M.parameters(), 1.); op.step(); sch.step()
    M.eval(); ar = Predictors(n, seed).ar()

    @torch.no_grad()
    def f(H, t, V, ok, col, want):
        mu, _ = ar(H, t)
        if kind == 'mt3': S = M(n, H, t, V, torch.tensor(ok))
        else: S = M(torch.tensor(feats(n, H, cf, t, 1), dtype=torch.float32), torch.tensor((V[None] - H[t - 1][:, None]) / n.S[:, None], dtype=torch.float32), torch.tensor(ok))
        Z = log_sinkhorn(S, M.z.reshape(1, 1)); return Z[:, :-1].numpy().astype(float), mu
    return f


class TrackFormer(nn.Module):
    """Track queries that attend to all readings of a slot (MT3)."""
    def __init__(s, N, Q, d=48, L=8):
        super().__init__(); s.L, s.Q = L, Q; s.q = nn.Linear(L * Q + Q + 2, d); s.e = nn.Embedding(N, d); s.v = nn.Linear(Q * 2, d); s.enc = nn.TransformerEncoderLayer(d, 4, 96, 0., batch_first=True, norm_first=True); s.dec = nn.ModuleList([nn.TransformerDecoderLayer(d, 4, 96, 0., batch_first=True, norm_first=True) for _ in range(2)]); s.o = nn.Linear(d, 2 * Q); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias); s.z = nn.Parameter(torch.tensor(-1.))
    def forward(s, n, H, t, V, ok):
        lo, hi = n.X[:n.T0].mean((0, 1)), n.X[:n.T0].std((0, 1)); w = np.clip((H[t - s.L:t] - H[t - 1]) / n.S / 3, -8, 8).transpose(1, 0, 2).reshape(n.N, -1); a = 2 * np.pi * n.tod[t] / n.P
        q = torch.tensor(np.concatenate([w, (H[t - 1] - lo) / hi, np.tile([np.sin(a), np.cos(a)], (n.N, 1))], 1), dtype=torch.float32); v = torch.tensor((V - lo) / hi, dtype=torch.float32)
        h = (s.q(q) + s.e.weight)[None]; m = s.enc(s.v(torch.cat([v, torch.sin(6 * v)], -1))[None])
        for l in s.dec: h = l(h, m)
        o = s.o(h)[0]; mu, ls = o[:, :s.Q] + torch.tensor(n.prof[n.tod[t]] / n.S * .7, dtype=torch.float32), o[:, s.Q:].clamp(-4, 3); d = torch.tensor((V[None] - H[t - 1][:, None]) / n.S[:, None], dtype=torch.float32); r = (d - mu[:, None]) * torch.exp(-ls[:, None])
        return (-ls[:, None] - 2.5 * torch.log1p(r ** 2 / 4)).sum(-1).masked_fill(~ok, -1e4)


def linker(net, seed=0):
    """Linking by content: a boosted classifier decides whether two readings come from the same device."""
    import lightgbm as lgb
    n = net; rg = np.random.default_rng(seed); H = n.X[:n.T0]; F, y = [], []
    f = lambda H, t, V: np.concatenate([((V[None] - H[t - 1][:, None]) / n.S[:, None]), np.abs((V[None] - H[t - 1][:, None]) / n.S[:, None]), (V[None] - H[t - n.P][:, None]) / n.S[:, None], (V[None] - n.lvl[n.tod[t]][:, None]) / n.S[:, None], np.broadcast_to((n.prof[n.tod[t]] / n.S)[:, None], (n.N, len(V), n.Q)), np.full((n.N, len(V), 1), n.tod[t])], -1)
    for t in rg.choice(np.arange(n.P + 2, n.T0), min(500, n.T0 - n.P - 2), replace=False):
        A = f(H, t, H[t]); idx = np.arange(n.N); j = rg.integers(0, n.N, (n.N, 4)); d = np.abs(H[t][None] - H[t - 1][:, None])[..., 0]; near = np.argsort(d, 1)[:, :4]; j = np.concatenate([j, near], 1)
        F.append(A[idx, idx]); y.append(np.ones(n.N)); F.append(A[idx[:, None], j].reshape(-1, A.shape[-1])); y.append((j == idx[:, None]).ravel().astype(float))
    F = np.concatenate(F); y = np.concatenate(y); k = rg.permutation(len(F))[:200000]
    m = lgb.LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=.08, n_jobs=1, verbose=-1, seed=seed).fit(F[k], y[k]).booster_; ar = Predictors(n, seed).ar()

    def g(H, t, V, ok, col, want):
        A = f(H, t, V); L = np.full(ok.shape, -50.); L[ok] = m.predict(A[ok], raw_score=True, num_threads=1); return L, ar(H, t)[0]
    return g
