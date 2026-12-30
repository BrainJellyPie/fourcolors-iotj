"""Cost of the identity if only the true sender counts as correct.
strict99: smallest share of long frames, on a grid of 1/64, with which at least 99 % of the received messages are assigned to their true sender.
          Messages, losses, trained models, codes, and rule are those of `extra99` and `cost3`, only the criterion differs. No interpolation: the
          share itself and the next smaller one on the grid are both simulated. Every tested point is stored with both kinds of accuracy.
unique:   unique addresses in frames of the same two sizes without the help of the reading, on the same messages and losses."""
from twosize import *
G = 64; GOAL = 99.


def strict99(a):
    name, b, seed = a; key = f'{name}_{b}_{seed}'
    if have('strict99', key): return key
    S = st.commission(name, seed); n = S['net']; D = S['D']; lost = st.losses(n.T - n.T0, n.N, .05, seed); pt = {}
    if b >= D: return out('strict99', key, dict(N=n.N, D=D, b=b, share=0., fits=True, points={}))
    def f(k):
        if k not in pt: r = run_one(S, lost, 'colored', 'rule', k / G, b, seed)[0]; pt[k] = dict(strict=float(r['strict']), same=float(r['final']), long=float(r['long']))
        return pt[k]['strict']
    prev = load_('strict99', f'{name}_{b}_0') if seed else None; loose = load_('extra99', key) or dict(share=.5); k = int(np.ceil((prev['share'] if prev else loose['share']) * G - 1e-9)); k = min(max(k, 0), G - 1); lo, hi = -1, G
    while True:
        if f(k) >= GOAL: hi = min(hi, k)
        else: lo = max(lo, k)
        if hi - lo <= 1: break
        y = lambda j: 99.97 if j >= G else pt[j]['strict']
        if lo < 0: k = max(0, hi - (1 if len(pt) < 3 else 4 * len(pt)))
        elif len(pt) > 6: k = (lo + hi) // 2
        else:
            y0, y1 = lgt_(y(lo)), lgt_(y(hi)); x = lo + (lgt_(GOAL) - y0) / max(y1 - y0, 1e-9) * (hi - lo); k = int(np.clip(np.ceil(x), lo + 1, hi - 1))
    return out('strict99', key, dict(N=n.N, D=D, b=b, share=hi / G, fits=False, points={str(k): v for k, v in sorted(pt.items())})) + f' {hi}/{G} runs {len(pt)} strict {pt[hi]["strict"] if hi < G else -1:.2f}'


def full(a):
    """All frames long: the full code alone has to name the true sender of every received message."""
    name, seed = a; S = st.commission(name, seed); n = S['net']; lost = st.losses(n.T - n.T0, n.N, .05, seed); r = run_one(S, lost, 'colored', 'rule', 1., 4, seed)[0]
    return out('strictfull', f'{name}_{seed}', dict(strict=float(r['strict']), long=float(r['long'])))


def unique(a):
    """2**b of the N sensors have a short address in each slot, passed on in turn; a share of the others sends the full address, the rest repeats a short one,
    and the gateway chooses at random among the sensors with the same short address. Reports the share of long frames and of true senders."""
    name, seed = a; S = st.commission(name, seed); n = S['net']; N, D = n.N, S['D']; Tt = n.T - n.T0; lost = st.losses(Tt, N, .05, seed); rg = np.random.default_rng(seed + 4242); o = dict(N=N, D=D, rows=[])
    for b in range(D):
        m = 2 ** b
        for goal in (1., .99):
            L = right = tot = 0; need = max(0., goal * N - m)
            for t in range(Tt):
                order = np.roll(np.arange(N), -(t * m) % N); nl = int(np.floor(need)) + (rg.random() < need - np.floor(need)); long_ = np.zeros(N, bool); long_[order[N - nl:]] = nl > 0; short = order[:N - nl]; tag = np.arange(len(short)) % m; got = ~lost[t]
                L += (long_ & got).sum(); tot += got.sum(); right += (long_ & got).sum()
                for g in range(m):
                    who = short[tag == g]; r = who[got[who]]
                    if len(r): right += (rg.permutation(who)[:len(r)] == r).sum()
            o['rows'].append(dict(b=b, goal=goal, long=float(L / tot), strict=float(100 * right / tot)))
    return out('unique', f'{name}_{seed}', o)


JOBS.update(strict99=strict99, strictfull=full, unique=unique)

