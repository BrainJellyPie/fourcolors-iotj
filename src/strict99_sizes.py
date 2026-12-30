"""Share of long frames for 99 % true senders with other numbers of sensors, 4 free bits, first repetition (same search as `strict99`)."""
from strict99 import *


def strictsize(a):
    com, start = a; b, seed = 4, 0; key = f'{com}_{b}_{seed}'
    if have('strict99', key): return key
    S = st.commission(com, seed); n = S['net']; D = S['D']; lost = st.losses(n.T - n.T0, n.N, .05, seed); pt = {}
    def f(k):
        if k not in pt: r = run_one(S, lost, 'colored', 'rule', k / G, b, seed)[0]; pt[k] = dict(strict=float(r['strict']), same=float(r['final']), long=float(r['long']))
        return pt[k]['strict']
    k = int(round(start * G)); lo, hi = -1, G
    while True:
        if f(k) >= GOAL: hi = min(hi, k)
        else: lo = max(lo, k)
        if hi - lo <= 1: break
        y = lambda j: 99.97 if j >= G else pt[j]['strict']
        if lo < 0: k = max(0, hi - (1 if len(pt) < 3 else 4 * len(pt)))
        elif len(pt) > 6: k = (lo + hi) // 2
        else: y0, y1 = lgt_(y(lo)), lgt_(y(hi)); x = lo + (lgt_(GOAL) - y0) / max(y1 - y0, 1e-9) * (hi - lo); k = int(np.clip(np.ceil(x), lo + 1, hi - 1))
    return out('strict99', key, dict(N=n.N, D=D, b=b, share=hi / G, fits=False, points={str(k): v for k, v in sorted(pt.items())})) + f' {hi}/{G} runs {len(pt)}'


def strictinst(a):
    """The threshold for the share found by `strict99` is taken from the installation period."""
    name, b, seed = a; key = f'{name}_{b}_{seed}'
    if have('strictinst', key): return key
    q = load_('strict99', key)['share']; S = st.commission(name, seed); n = S['net']; D = S['D']; lost = st.losses(n.T - n.T0, n.N, .05, seed)
    tg = tags.Nested(n, S['cm'], S['tab'], D, S['ed'], [b, D], target=b + q * (D - b)); r, x = dec(S, tg, lost); v = float(strict(x['settled'], lost))
    return out('strictinst', key, dict(share=q, long=share_long(tg, lost, b), strict=v, same=r['settled'])) + f' {q} {v:.2f}'


JOBS.update(strictsize=strictsize, strictinst=strictinst)

START = dict(homesN512=.85, trafficN256=.8, homesN256=.78, homesN32=.1, homesN64=.45, trafficN32=.3, trafficN64=.52, museumN32=.05, heatN32=0.)      # first tested shares
