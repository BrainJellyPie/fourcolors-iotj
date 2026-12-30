"""Two frame sizes: a short tag of s bits in ordinary frames, the full code (a unique address) in long frames.
Tag codes: 'colored' (nested coloring of the confusion graph) or 'random' (a new random order of equally spread unique codes in each slot).
Long frames: 'rule' (rule of the device with change, density, and offset), 'step' (change only), 'turn' (regular intervals, known to the gateway).
All combinations use the same gateway decoder, and the gateway uses the frame size as evidence whenever the choice follows a rule."""
from common import *
from frames import ShortOrAddress


def random_codes(net, D, L, NB, seed):
    """Balanced random codes: every code is unique, the first bits split the sensors into groups of equal size."""
    rg = np.random.default_rng(seed + 811); base = np.floor(np.arange(net.N) * 2 ** D / net.N).astype(np.int64)
    return np.stack([np.stack([rg.permutation(base) for _ in range(NB)], 1) for _ in range(L)])


class Turn(tags.Nested):
    """Long frames at regular intervals that the gateway knows."""
    def plan(s, share, Tt, b):
        N = s.net.N; ph = np.arange(N) / N; k = np.arange(Tt)[:, None]; s.on = np.floor((k + 1) * share + ph) - np.floor(k * share + ph) > 0
        s.b = b; s.variable = False; return s

    def send(s, h, i, v, u):
        t = s.net.T0 + h; ln = np.where(s.on[h, i], s.D, s.b); return ln, s.tab[t % len(s.tab)][i, tags.bins_of(s.edges, v[:, 0])] >> (s.D - ln)

    def accepts(s, h, v, ln, code):
        return super().accepts(h, v, ln, code) & (s.on[h][:, None] == (ln == s.D)[None])

    def length(s, Tt): return np.where(s.on[:Tt], s.D, s.b).astype(float)


def make(S, lost, codes, choice, q, b=4, seed=0):
    n = S['net']; D = S['D']; Tt = len(lost)
    tab = S['tab'] if codes == 'colored' else random_codes(n, D, len(S['tab']), S['tab'].shape[2], seed)
    if q <= 0 or b >= D: return tags.Nested(n, S['cm'], tab, D, S['ed'], [min(b, D)], a=0.0)
    if choice == 'turn': return Turn(n, S['cm'], tab, D, S['ed'], [b, D], a=0.0).plan(q, Tt, b)
    kw = dict(crowd='none', offsets=0.) if choice == 'step' else {}
    return tags.Nested(n, S['cm'], tab, D, S['ed'], [b, D], a=0.0, **kw).meet(b + q * (D - b), lost)


def strict(got, lost):
    r = ~lost; return 100 * ((got == np.arange(got.shape[1])[None]) & r).sum() / r.sum()


def run_one(S, lost, codes, choice, q, b=4, seed=0, **kw):
    n = S['net']; tg = make(S, lost, codes, choice, q, b, seed); x = decode(n, S['sm'], tg, lost, **kw); L = tg.length(len(lost)); a, ok = score(n, x['settled'], lost)
    return dict(codes=codes, choice=choice, q=q, b=b, final=100 * a, now=100 * score(n, x['now'], lost)[0], strict=strict(x['settled'], lost), long=float((L[~lost] > b).mean())), x, ok, L


def fixedcmp(a):
    """Same decoder, same number of bits in every frame: colored against balanced random codes."""
    name, seed, bits = a; key = f'{name}_{seed}'
    f = f'{RES}/fixedcmp/{key}.json'; o = json.load(open(f)) if os.path.exists(f) else dict(rows=[])
    S = st.commission(name, seed); n = S['net']; lost = st.losses(n.T - n.T0, n.N, .05, seed); o.update(N=n.N, D=S['D']); done = {(r['codes'], r['b']) for r in o['rows']}
    for b in bits:
        if b >= S['D']: continue
        for c in ('colored', 'random'):
            if (c, b) in done: continue
            r = run_one(S, lost, c, 'rule', 0., b, seed)[0]; o['rows'].append(r); out('fixedcmp', key, o)
    return key + ' ' + ' '.join(f"{r['codes'][0]}{r['b']}:{r['final']:.2f}" for r in o['rows'])


def factorial(a):
    """Two kinds of codes x three ways to choose the long frames, one frame in four is long."""
    name, seed = a; key = f'{name}_{seed}'
    if have('factorial', key): return key
    S = st.commission(name, seed); n = S['net']; lost = st.losses(n.T - n.T0, n.N, .05, seed); o = dict(N=n.N, D=S['D'], rows=[]); keep = {}
    for c in ('colored', 'random'):
        for ch in ('rule', 'step', 'turn'):
            r, x, ok, L = run_one(S, lost, c, ch, .25, 4, seed); o['rows'].append(r); keep[f'{c}_{ch}'] = x['settled'].astype(np.int16)
            if (c, ch) == ('colored', 'rule'): keep['long'] = L > 4
            if (c, ch) == ('random', 'step'): keep['long_event'] = L > 4
    os.makedirs(f'{RES}/factorial', exist_ok=True); np.savez_compressed(f'{RES}/factorial/{key}.npz', lost=lost, **keep)
    out('factorial', key, o); return key + ' ' + ' '.join(f"{r['codes'][0]}-{r['choice']}:{r['final']:.2f}" for r in o['rows'])


JOBS.update(fixedcmp=fixedcmp, factorial=factorial)



# ------------------------------------------------------------------ further experiments with one long frame in four
def nominal2(S, seed=0, q=.25, b=4):
    """Threshold of the rule for one long frame in four with 5 % loss."""
    n = S['net']; lost = st.losses(n.T - n.T0, n.N, .05, seed); tg = make(S, lost, 'colored', 'rule', q, b, seed); return float(tg.a[0] - tg.base[0])


def fresh(S, dev, b=4): return tags.Nested(S['net'], S['cm'], S['tab'], S['D'], S['ed'], [b, S['D']], a=dev)


def share_long(tg, lost, b=4): L = tg.length(len(lost)); return float((L[~lost] > b).mean())


def robust(a):
    """Losses, bursts, and moved devices; the devices keep the threshold for 5 % loss."""
    name, seed = a; key = f'{name}_{seed}'
    if have('robust', key): return key
    S = st.commission(name, seed); n = S['net']; N, T0 = n.N, n.T0; Tt = n.T - T0; dev = nominal2(S, seed); ne = bl.Predictors(n, seed).neural(S['sm']); o = dict(N=N, D=S['D'])
    for p in (0., .1, .2, .3, .4):
        lost = st.losses(Tt, N, p, seed); r = dec(S, fresh(S, dev), lost, ploss=max(p, .01))[0]; rt = ShortOrAddress(n, .25, Tt, seed, 'surprise'); r['event'] = 100 * score(n, bl.track(n, rt, lost, ne, soft=True), lost)[0]; o[f'loss {p}'] = r
        if p in (.1, .3): o[f'burst {p}'] = dec(S, fresh(S, dev), bursts(Tt, N, p, 4, seed), ploss=p)[0]
    lost = st.losses(Tt, N, .05, seed); rg = np.random.default_rng(seed); X0 = n.X.copy(); f = .1
    w = rg.permutation(N)[:2 * max(1, round(f * N / 2))]; tau = T0 + Tt // 4; n.X = X0.copy(); n.X[tau:, w] = X0[tau:, np.roll(w.reshape(-1, 2), 1, 1).ravel()]
    r, x = dec(S, fresh(S, dev), lost); ok = score(n, x['settled'], lost)[1][Tt // 4:]; r['others'] = 100 * np.nanmean(np.delete(ok, w, 1)); r['moved'] = 100 * np.nanmean(ok[:, w]); o['moved'] = r; n.X = X0
    # threshold from the installation period instead of the period of operation
    tg = tags.Nested(n, S['cm'], S['tab'], S['D'], S['ed'], [4, S['D']], target=4 + .25 * (S['D'] - 4)); r = dec(S, tg, lost)[0]; r['long'] = share_long(tg, lost); o['installation constant'] = r
    return out('robust', key, o)


def lgt_(p): p = min(max(p, .5), 99.97); return float(np.log10(p / (100 - p)))


def widths(a):
    """Other tag sizes in the short frame, as they follow from other widths of the reading."""
    name, seed = a; key = f'{name}_{seed}'
    if have('widths', key): return key
    S = st.commission(name, seed); n = S['net']; lost = st.losses(n.T - n.T0, n.N, .05, seed); o = dict(N=n.N, D=S['D'], rows=[])
    for b in (2, 3, 5):
        for q in (.25, .5):
            if b < S['D']: o['rows'].append(run_one(S, lost, 'colored', 'rule', q, b, seed)[0])
    return out('widths', key, o)


def install(a):
    """Length of the installation period, all networks."""
    name, days, seed = a; key = f'{name}_{days}_{seed}'
    if have('install', key): return key
    X, P, q, wk, T0, Tt = st.series(name)
    if X.shape[1] > 128: X = X[:, np.sort(np.random.default_rng(2026 + seed).permutation(X.shape[1])[:128])]
    k = days * P; S = st.commission(f'{name}_d{days}', seed, X=(X[T0 - k:], P, q, wk[T0 - k:], k, Tt)) if k < T0 else st.commission(name, seed); n = S['net']; lost = st.losses(Tt, n.N, .05, seed)
    return out('install', key, dict(days=min(days, T0 // P), **run_one(S, lost, 'colored', 'rule', .25, 4, seed)[0]))


def months(a):
    """Ten months after one installation, threshold from the installation period."""
    seed = a[0]; key = f'year_{seed}'
    if have('months', key): return key
    S = st.commission('year', seed); n = S['net']; lost = st.losses(n.T - n.T0, n.N, .05, seed); tg = tags.Nested(n, S['cm'], S['tab'], S['D'], S['ed'], [4, S['D']], target=4 + .25 * (S['D'] - 4)); r, x = dec(S, tg, lost); ok = score(n, x['settled'], lost)[1]; L = tg.length(len(lost))
    return out('months', key, dict(N=n.N, all=r, rows=[(100 * float(np.nanmean(ok[j:j + 720])), float((L[j:j + 720][~lost[j:j + 720]] > 4).mean())) for j in range(0, len(ok) - 700, 720)]))


JOBS.update(robust=robust, widths=widths, install=install, months=months)


def streaks(ok, lost):
    """Share of all received messages that belong to an unbroken series of at least k wrong assignments of one sensor, k = 1, 2, ..., 200."""
    c = np.zeros(202)
    for i in range(ok.shape[1]):
        r = 0
        for v in np.r_[ok[:, i][~np.isnan(ok[:, i])], 1.]:
            if v < .5: r += 1
            elif r: c[min(r, 201)] += r; r = 0
    return (100 * c[::-1].cumsum()[::-1] / (~lost).sum())[1:201].tolist()


def parts2(a):
    """One part removed at a time, one long frame in four."""
    import model
    name, seed = a; key = f'{name}_{seed}'
    if have('parts2', key): return key
    S = st.commission(name, seed); n = S['net']; lost = st.losses(n.T - n.T0, n.N, .05, seed); D = S['D']; q = 4 + .25 * (D - 4); al = [4, D]; o = {}
    def go(tab=None, ed=0, rule=None, **kw):
        tg = tags.Nested(n, S['cm'], S['tab'] if tab is None else tab, D, S['ed'] if ed == 0 else ed, al, a=0.0, **(rule or {})).meet(q, lost); return dec(S, tg, lost, **kw)
    r, x = go(); o['full'] = r['settled']; o['streak full'] = streaks(score(n, x['settled'], lost)[1], lost)
    one = np.repeat(S['tab'][:1], len(S['tab']), 0); r, x = go(tab=one); o['one table'] = r['settled']; o['streak one'] = streaks(score(n, x['settled'], lost)[1], lost)
    o['no size evidence'] = go(use_length=False)[0]['settled']; o['no exclusion'] = go(exclude=False)[0]['settled']; o['no shared change'] = go(shared=False)[0]['settled']; o['no smoothing'] = go(lag=1)[0]['settled']
    e = model.EPS1; model.EPS1 = 0.; o['no recovery'] = go()[0]['settled']; model.EPS1 = e
    K1 = S['cm'].confusion(4, None); t1, _ = tags.nested_table(K1, n.P, n.N, seed); o['one range'] = go(tab=t1, ed=None)[0]['settled']; S['cm'].confusion(4, S['ed'])
    fx = lambda tab: dec(S, tags.Nested(n, S['cm'], tab, D, S['ed'], [4], a=0.0), lost)[1]
    for k, tab in (('short', S['tab']), ('short one', one)): x = fx(tab); s_, ok = score(n, x['settled'], lost); o[k] = 100 * s_; o['streak ' + k] = streaks(ok, lost)
    return out('parts2', key, o)


JOBS.update(parts2=parts2)


def conditions(a):
    """Accuracy in frames of 2 bytes and with one long frame in four for one condition of the study on the identity entropy."""
    com, seed = a; key = f'{com}_{seed}'
    if have('conditions', key): return key
    S = st.commission(com, seed); n = S['net']; lost = st.losses(n.T - n.T0, n.N, .05, seed); o = dict(N=n.N, D=S['D'])
    for q in (0., .25): r = run_one(S, lost, 'colored', 'rule', q, 4, seed)[0]; o[str(q)] = r['final']; o[f'now {q}'] = r['now']
    return out('conditions', key, o)


JOBS.update(conditions=conditions)


def sizes(a):
    """Larger shares of long frames for other numbers of sensors."""
    com, seed = a; key = f'{com}_{seed}'
    if have('sizes', key): return key
    S = st.commission(com, seed); n = S['net']; lost = st.losses(n.T - n.T0, n.N, .05, seed); o = dict(N=n.N, D=S['D'])
    for q in (.125, .5, .75): o[str(q)] = run_one(S, lost, 'colored', 'rule', q, 4, seed)[0]['final']
    return out('sizes', key, o)


def dectime(a):
    """Decoder time for one slot, one process."""
    import time
    o = {}
    for com in ('homesN32', 'homesN64', 'homes', 'homesN256', 'homesN512', 'trafficN32', 'trafficN64', 'traffic', 'trafficN256', 'heatN32', 'heat', 'museumN32', 'museum'):
        S = st.commission(com, 0); n = S['net']; Tt = 120; lost = st.losses(Tt, n.N, .05, 0); full = st.losses(n.T - n.T0, n.N, .05, 0); tg = make(S, full, 'colored', 'rule', .25, 4, 0); decode(n, S['sm'], tg, lost[:3], T1=n.T0 + 3); t = time.time(); decode(n, S['sm'], tg, lost, T1=n.T0 + Tt); nm = com.split('N')[0] if 'N' in com else com; o[f'{nm}_{n.N}'] = 1000 * (time.time() - t) / Tt
    return out('scale', 'timing2', o)


JOBS.update(sizes=sizes, dectime=dectime)


def extra99(a):
    """Share of long frames that reaches 99 % accuracy when the reading leaves b free bits (0 to 6) in the short frame."""
    name, b, seed = a; key = f'{name}_{b}_{seed}'
    if have('extra99', key): return key
    S = st.commission(name, seed); n = S['net']; D = S['D']; lost = st.losses(n.T - n.T0, n.N, .05, seed); acc = {}
    if b >= D: return out('extra99', key, dict(N=n.N, D=D, b=b, share=0., acc={}))
    def f(q):
        if q not in acc: acc[q] = 99.97 if q >= 1 else run_one(S, lost, 'colored', 'rule', q, b, seed)[0]['final']
        return acc[q]
    lo, hi = 0., 1.
    if b >= 5 and f(0.) >= 99: hi = 0.
    for _ in range(4):
        if hi <= 0: break
        m = (lo + hi) / 2
        if f(m) >= 99: hi = m
        else: lo = m
    if hi > 0:
        y0, y1 = lgt_(f(lo)), lgt_(f(hi)); x = 0. if y0 >= lgt_(99.) else lo + (lgt_(99.) - y0) / max(y1 - y0, 1e-9) * (hi - lo)
    else: x = 0.
    return out('extra99', key, dict(N=n.N, D=D, b=b, share=float(x), acc={str(k): float(v) for k, v in sorted(acc.items())}))


def rival(a):
    """Random codes with the address after unusual changes and the complete decoder, other shares of long frames."""
    name, seed = a; key = f'{name}_{seed}'
    if have('rival', key): return key
    S = st.commission(name, seed); n = S['net']; lost = st.losses(n.T - n.T0, n.N, .05, seed); o = {}
    for q in (.125, .5): r = run_one(S, lost, 'random', 'step', q, 4, seed)[0]; o[str(q)] = r['final']; o[f'now {q}'] = r['now']
    return out('rival', key, o)


JOBS.update(extra99=extra99, rival=rival)
