"""Compiled kernels: transition weights, chain decoder with message passing, swap probabilities, colorings, Bethe approximation, rule of the device."""
import numpy as np, numba as nb

F64 = nb.float64


@nb.njit(cache=True, fastmath=True, error_model='numpy')
def _cdf(x):
    if x > 40.0:
        return 1.0
    if x < -40.0:
        return 0.0
    return 1.0 / (1.0 + np.exp(-x))


@nb.njit(cache=True, fastmath=True, error_model='numpy')
def mix_mass(d, w, mu, sc, hq):
    """Probability mass of a rounded increment d under a mixture of logistics (hq = half a quantum)."""
    p = 0.0
    for c in range(w.shape[0]):
        s = sc[c]
        a = (d - mu[c]) / s
        h = hq / s
        p += w[c] * (_cdf(a + h) - _cdf(a - h))
    return p


@nb.njit(cache=True, fastmath=True, error_model='numpy')
def transition(u, v, lev, par, hq, eps, floor):
    """Mass of value v after value u for one sensor, all quantities.
    par[Q, 3C+1] = weights, shifts, scales, pull; everything in units of S_i, see (5)."""
    Q = u.shape[0]
    C = (par.shape[1] - 1) // 3
    out = 1.0
    for z in range(Q):
        rho = par[z, 3 * C]
        d = v[z] - u[z] - rho * (lev[z] - u[z])
        p = 0.0
        for c in range(C):
            s = par[z, 2 * C + c]
            a = (d - par[z, C + c]) / s
            h = hq[z] / s
            p += par[z, c] * (_cdf(a + h) - _cdf(a - h))
        out *= (1.0 - eps) * p + eps * floor[z]
    return out


@nb.njit(cache=True, fastmath=True, error_model='numpy', parallel=False)
def fill_transitions(TR, t, cand, nc, V, par, lev, S, hq, eps, FL, cv, ncv, G, tw):
    """TR[g, i, k', k] for the slot stored at ring position tw.  cv[g, i, k', Q]: values of the candidates g+1 slots ago."""
    N = nc.shape[0]
    Q = V.shape[1]
    u = np.empty(Q)
    v = np.empty(Q)
    lv = np.empty(Q)
    for i in range(N):
        for g in range(G):
            for z in range(Q):
                lv[z] = lev[g, i, z] / S[i, z]
            for a in range(ncv[g, i]):
                for z in range(Q):
                    u[z] = cv[g, i, a, z] / S[i, z]
                for k in range(nc[i]):
                    m = cand[i, k]
                    for z in range(Q):
                        v[z] = V[m, z] / S[i, z]
                    TR[tw, g, i, a, k] = transition(u, v, lv, par[g, i], hq[i], eps[g, i], FL[i, m])


@nb.njit(cache=True, fastmath=True, error_model='numpy')
def window_bp(TR, cand, nc, nm, bmsg, alpha, post, pmiss, order, G, ploss, outer, inner, pinned, scale):
    """Exact chain smoothing for each sensor + exclusion between sensors, repeated.
    order: ring positions, the first G are frozen slots.  alpha at the frozen slots is kept.
    scale[tw, m]: a constant per message (cancels because each message has exactly one sender)."""
    W = order.shape[0]
    N = nc.shape[1]
    K = cand.shape[2]
    M = scale.shape[1]
    beta = np.zeros((W, K))
    al = np.zeros((W, K))
    phi = np.zeros((W, N, K))
    pobs = 1.0 - ploss
    lp = np.empty(G + 1)
    lp[0] = 1.0
    for g in range(1, G + 1):
        lp[g] = lp[g - 1] * ploss
    mu = np.zeros((N, K))
    for it in range(outer):
        for i in range(N):
            # forward
            for w in range(G):
                r = order[w]
                for k in range(nc[r, i]):
                    al[w, k] = alpha[r, i, k]
            for w in range(G, W):
                r = order[w]
                n = nc[r, i]
                for k in range(n):
                    s = 0.0
                    for g in range(G):
                        p = order[w - g - 1]
                        sg = 0.0
                        for a in range(nc[p, i]):
                            sg += al[w - g - 1, a] * bmsg[p, i, a] * TR[r, g, i, a, k]
                        s += lp[g] * sg
                    al[w, k] = pobs * s / scale[r, cand[r, i, k]] + 1e-200
            Z = 0.0
            for g in range(G):
                w = W - 1 - g
                r = order[w]
                s = 0.0
                for k in range(nc[r, i]):
                    s += al[w, k] * bmsg[r, i, k]
                Z += lp[g] * s
            # backward
            for w in range(W - 1, G - 1, -1):
                r = order[w]
                for a in range(nc[r, i]):
                    s = lp[W - 1 - w] if W - 1 - w < G else 0.0
                    for g in range(G):
                        if w + g + 1 < W:
                            q = order[w + g + 1]
                            sg = 0.0
                            for k in range(nc[q, i]):
                                sg += TR[q, g, i, a, k] / scale[q, cand[q, i, k]] * bmsg[q, i, k] * beta[w + g + 1, k]
                            s += lp[g] * pobs * sg
                    beta[w, a] = s
            for w in range(G, W):
                r = order[w]
                occ = 0.0
                for k in range(nc[r, i]):
                    phi[w, i, k] = al[w, k] * beta[w, k]
                    occ += phi[w, i, k] * bmsg[r, i, k]
                miss = Z - occ
                lo = 1e-9 * Z + 1e-250
                if miss < lo:
                    miss = lo
                for k in range(nc[r, i]):
                    phi[w, i, k] = min(phi[w, i, k] / miss, 1e12)
                    if pinned[r, i] == 1:
                        phi[w, i, k] = 1e12
                    alpha[r, i, k] = al[w, k]
        # exclusion: every message has one sender, every sensor sends at most one message
        for w in range(G, W):
            r = order[w]
            for _ in range(inner):
                tot = np.zeros(M)
                for i in range(N):
                    s = 1.0
                    for k in range(nc[r, i]):
                        s += phi[w, i, k] * bmsg[r, i, k]
                    for k in range(nc[r, i]):
                        mu[i, k] = phi[w, i, k] / max(s - phi[w, i, k] * bmsg[r, i, k], 1.0)
                        if mu[i, k] > 1e12:
                            mu[i, k] = 1e12
                        tot[cand[r, i, k]] += mu[i, k]
                for i in range(N):
                    for k in range(nc[r, i]):
                        x = tot[cand[r, i, k]] - mu[i, k]
                        if x < 1e-9 * tot[cand[r, i, k]] + 1e-9:
                            x = 1e-9 * tot[cand[r, i, k]] + 1e-9
                        bmsg[r, i, k] = 1.0 / x if pinned[r, i] == 0 else 1.0
    for w in range(G, W):
        r = order[w]
        for i in range(N):
            s = 1.0
            for k in range(nc[r, i]):
                s += phi[w, i, k] * bmsg[r, i, k]
            for k in range(nc[r, i]):
                post[r, i, k] = phi[w, i, k] * bmsg[r, i, k] / s
            pmiss[r, i] = 1.0 / s
    return 0


@nb.njit(cache=True, error_model='numpy')
def renorm(alpha, bmsg, nc, order, G):
    """Rescale the frozen forward messages (one constant per sensor)."""
    N = nc.shape[1]
    for i in range(N):
        mx = 0.0
        for w in range(G):
            r = order[w]
            for k in range(nc[r, i]):
                mx = max(mx, alpha[r, i, k] * bmsg[r, i, k])
        if mx > 0:
            for w in range(G):
                r = order[w]
                for k in range(nc[r, i]):
                    alpha[r, i, k] /= mx


@nb.njit(cache=True, fastmath=True, error_model='numpy')
def swap_rate(X, t_idx, phase, NP, bins, NB, U, par, lev, S, hq, eps, floor, skip):
    """Mean swap probability (7) of sensors i and j if they shared a tag, for each part of the day and range of the reading.
    X[t, N, Q] true values, U[t, N, Q] true previous values, bins[t, N] range of the reading, skip[t, N] messages to leave out."""
    T, N, Q = X.shape
    kap = np.zeros((NP, NB, N, N), dtype=np.float32)
    cnt = np.zeros(NP)
    L = np.empty((N, N))
    u = np.empty((N, Q)); lv = np.empty((N, Q))
    v = np.empty(Q)
    for tt in range(T):
        cnt[phase[tt]] += 1
        for i in range(N):
            for z in range(Q):
                u[i, z] = U[tt, i, z] / S[i, z]
                lv[i, z] = lev[tt, i, z] / S[i, z]
        for i in range(N):
            for j in range(N):
                for z in range(Q):
                    v[z] = X[tt, j, z] / S[i, z]
                L[i, j] = np.log(transition(u[i], v, lv[i], par[tt, i], hq[i], eps, floor[i]) + 1e-300)
        p = phase[tt]
        for i in range(N):
            for j in range(i + 1, N):
                if skip[tt, i] or skip[tt, j]:
                    continue
                same = True
                for z in range(Q):
                    if abs(X[tt, i, z] - X[tt, j, z]) > 1e-9:
                        same = False
                if same:
                    continue
                d = L[i, i] + L[j, j] - L[i, j] - L[j, i]
                if d > 18:
                    continue
                s = 1.0 / (1.0 + np.exp(d))
                a, b = bins[tt, i], bins[tt, j]
                if a == b:
                    kap[p, a, i, j] += s
                else:
                    kap[p, a, i, j] += 0.15 * s
                    kap[p, b, i, j] += 0.15 * s
    for p in range(NP):
        for b in range(NB):
            for i in range(N):
                for j in range(i + 1, N):
                    kap[p, b, i, j] /= max(cnt[p], 1.0)
                    kap[p, b, j, i] = kap[p, b, i, j]
    return kap


@nb.njit(cache=True, fastmath=True, error_model='numpy')
def paint(Wt, k, seed, sweeps, restarts):
    """Weighted minimum k-partition by greedy insertion and moves of single sensors (tags of correlation reuse)."""
    np.random.seed(seed)
    N = Wt.shape[0]
    best = np.zeros(N, dtype=np.int64)
    be = 1e300
    load = np.zeros((N, k))
    for r in range(restarts):
        c = -np.ones(N, dtype=np.int64)
        load[:] = 0.0
        deg = np.zeros(N)
        for i in range(N):
            deg[i] = Wt[i].sum() * (0.5 + np.random.random())
        for i in np.argsort(-deg):
            g = 0
            b = 1e300
            o = np.random.randint(k)
            for h in range(k):
                x = load[i, (h + o) % k]
                if x < b:
                    b = x
                    g = (h + o) % k
            c[i] = g
            for j in range(N):
                load[j, g] += Wt[i, j]
        for s in range(sweeps):
            ch = 0
            for i in np.random.permutation(N):
                o = c[i]
                g = o
                b = load[i, o] - 1e-12
                for h in range(k):
                    if load[i, h] < b:
                        b = load[i, h]
                        g = h
                if g != o:
                    c[i] = g
                    ch += 1
                    for j in range(N):
                        load[j, o] -= Wt[i, j]
                        load[j, g] += Wt[i, j]
            if ch == 0:
                break
        e = 0.0
        for i in range(N):
            e += load[i, c[i]]
        if e < be:
            be = e
            best[:] = c
    return best, be


@nb.njit(cache=True, fastmath=True, error_model='numpy')
def bethe_entropy(L, iters):
    """Lower bound on log2 of the permanent of exp(L), minus the log-likelihood of the true matching (the diagonal).
    Divided by N this is the identity entropy per message in bits (Bethe permanent)."""
    N = L.shape[0]
    P = np.empty((N, N))
    for i in range(N):
        mx = L[i, i]
        for j in range(N):
            mx = max(mx, L[i, j])
        for j in range(N):
            P[i, j] = np.exp(L[i, j] - mx)
    a = np.ones((N, N))
    b = np.ones((N, N))
    for it in range(iters):
        for i in range(N):
            s = 0.0
            for j in range(N):
                s += P[i, j] * b[i, j]
            for j in range(N):
                a[i, j] = P[i, j] / max(s - P[i, j] * b[i, j], 1e-300)
                if a[i, j] > 1e14: a[i, j] = 1e14
        for j in range(N):
            s = 0.0
            for i in range(N):
                s += a[i, j]
            for i in range(N):
                b[i, j] = 1.0 / max(s - a[i, j], 1e-14)
    # beliefs and Bethe free energy
    H = 0.0
    for i in range(N):
        s = 0.0
        for j in range(N):
            s += P[i, j] * b[i, j]
        for j in range(N):
            q = P[i, j] * b[i, j] / s
            if q > 1e-15:
                H += q * (np.log(P[i, j] + 1e-300) - np.log(q))
            if q < 1 - 1e-12:
                H += (1 - q) * np.log(1 - q)
    lt = 0.0
    for i in range(N):
        lt += np.log(P[i, i] + 1e-300)
    return (H - lt) / np.log(2.0) / N


# ------------------------------------------------------------------ rule of the device and nested coloring
@nb.njit(cache=True, error_model='numpy')
def rivals(u, v, habit, S, lcr, tail=1.25):
    """log2 of the estimated number of look-alikes, see (10).
    lcr: log2 of the density of the readings around v (summed over the quantities), habit: usual change, S: usual deviation, tail: exponent."""
    x = lcr
    for z in range(u.shape[0]):
        r = (v[z] - u[z] - habit[z]) / S[z]
        x += np.log2(S[z]) + tail * np.log2(1.0 + r * r)
    return x


@nb.njit(cache=True, error_model='numpy')
def tag_len(x, a, allowed):
    """Smallest allowed length that covers x + a bits."""
    y = x + a
    for l in allowed:
        if l >= y:
            return l
    return allowed[-1]


@nb.njit(cache=True, error_model='numpy')
def tag_lengths(X1, X0, habit, S, lcr, a, allowed, tail):
    N = X1.shape[0]
    out = np.zeros(N, np.int64)
    for i in range(N):
        out[i] = tag_len(rivals(X0[i], X1[i], habit[i], S[i], lcr[i], tail), a[i], allowed)
    return out


@nb.njit(cache=True, error_model='numpy')
def length_evidence(TR, cand, nc, V, ln, cv, ncv, habit, S, lcr, a, allowed, tw, slack, tail):
    """Frame size as evidence: factor slack if the rule of the device would have chosen the other size (only without a missing report)."""
    N = nc.shape[0]
    for i in range(N):
        for q in range(ncv[0, i]):
            for k in range(nc[i]):
                m = cand[i, k]
                l = tag_len(rivals(cv[0, i, q], V[m], habit[i], S[i], lcr[m], tail), a[i], allowed)
                if l != ln[m]:
                    TR[tw, 0, i, q, k] *= slack


@nb.njit(cache=True, fastmath=True, error_model='numpy')
def _split(W, idx, n, sweeps):
    """Balanced split of idx[:n] that keeps heavy pairs apart.  Returns side (0/1)."""
    side = np.zeros(n, np.int64)
    p = np.random.permutation(n)
    # greedy insertion with balance
    cap0, cap1 = (n + 1) // 2, n // 2
    if np.random.random() < 0.5:
        cap0, cap1 = cap1, cap0
    l0 = np.zeros(n); l1 = np.zeros(n)
    deg = np.zeros(n)
    for a in range(n):
        for b in range(n):
            deg[a] += W[idx[a], idx[b]]
    n0 = 0; n1 = 0
    for a in np.argsort(-deg * (0.7 + 0.6 * np.random.random(n))):
        s = 0 if l0[a] < l1[a] or (l0[a] == l1[a] and np.random.random() < 0.5) else 1
        if s == 0 and n0 >= cap0: s = 1
        if s == 1 and n1 >= cap1: s = 0
        side[a] = s
        if s == 0: n0 += 1
        else: n1 += 1
        for b in range(n):
            if s == 0: l0[b] += W[idx[a], idx[b]]
            else: l1[b] += W[idx[a], idx[b]]
    for sw in range(sweeps):
        ch = 0
        for a in np.random.permutation(n):
            ga = (l0[a] - l1[a]) if side[a] == 0 else (l1[a] - l0[a])       # gain of moving a
            bb = -1; bg = 1e-12
            for b in range(n):
                if side[b] != side[a]:
                    gb = (l0[b] - l1[b]) if side[b] == 0 else (l1[b] - l0[b])
                    g = ga + gb + 2 * W[idx[a], idx[b]]
                    if g > bg:
                        bg = g; bb = b
            if bb >= 0:
                sa = side[a]
                for c in range(n):
                    d = W[idx[a], idx[c]] - W[idx[bb], idx[c]]
                    if sa == 0:
                        l0[c] -= d; l1[c] += d
                    else:
                        l1[c] -= d; l0[c] += d
                side[a] = 1 - sa; side[bb] = sa
                ch += 1
        if ch == 0:
            break
    return side


@nb.njit(cache=True, fastmath=True, error_model='numpy')
def paint_tree(kap, phase_of_slot, D, L, eta, decay, seed, sweeps, memory):
    """Nested coloring (8): the first l bits of tab[slot, sensor, range] are a color with l bits, and the memory follows (S4)."""
    np.random.seed(seed)
    NP, NB, N, _ = kap.shape
    tab = np.zeros((L, N, NB), np.int64)
    mem = np.zeros((NB, N, N), np.float32)
    W = np.zeros((N, N))
    for s in range(L):
        for b in range(NB):
            K_ = kap[phase_of_slot[s], b]
            for i in range(N):
                for j in range(N):
                    x = K_[i, j] + 1e-6
                    if memory: x *= 1.0 + eta * mem[b, i, j]
                    W[i, j] = 0.0 if i == j else x
            code = np.zeros(N, np.int64)
            for d in range(D):
                new = np.zeros(N, np.int64)
                for g in range(1 << d):
                    n = 0
                    idx = np.empty(N, np.int64)
                    for i in range(N):
                        if code[i] == g:
                            idx[n] = i; n += 1
                    if n == 0: continue
                    if n == 1:
                        new[idx[0]] = 2 * g
                        continue
                    sd = _split(W, idx, n, sweeps)
                    for a in range(n):
                        new[idx[a]] = 2 * g + sd[a]
                code = new
            tab[s, :, b] = code
            if memory:
                for i in range(N):
                    for j in range(N):
                        # number of shared leading bits
                        x = code[i] ^ code[j]; c = 0
                        while x > 0:
                            x >>= 1; c += 1
                        mem[b, i, j] = decay * mem[b, i, j] + (0.0 if i == j else ((D - c) / D) ** 2)
    return tab


@nb.njit(cache=True, fastmath=True, error_model='numpy')
def loglik_matrix(U, V, lev, S, par, hq, eps, FL):
    """log mass of reading j under sensor i, given the true previous readings."""
    N, Q = U.shape
    L = np.empty((N, N)); u = np.empty(Q); v = np.empty(Q); lv = np.empty(Q)
    for i in range(N):
        for z in range(Q):
            u[z] = U[i, z] / S[i, z]; lv[z] = lev[i, z] / S[i, z]
        for j in range(N):
            for z in range(Q): v[z] = V[j, z] / S[i, z]
            L[i, j] = np.log(transition(u, v, lv, par[i], hq[i], eps, FL[i, j]) + 1e-300)
    return L
