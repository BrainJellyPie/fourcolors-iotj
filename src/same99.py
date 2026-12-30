"""The search of `strict99` for the accuracy that also accepts a sensor with the same reading: smallest share of long frames, on the grid of 1/64, with at least 99 %.
Points that `extra99` (shares of 1/16) and `strict99` have simulated on the same messages are used again."""
from strict99 import *


def same99(a):
    name, b, seed = a; key = f'{name}_{b}_{seed}'
    if have('same99', key): return key
    s, e = load_('strict99', key), load_('extra99', key)
    if s['fits']: return out('same99', key, dict(N=s['N'], D=s['D'], b=b, share=0., fits=True, points={}))
    pt = {int(k): v['same'] for k, v in s['points'].items()}; pt.update({int(round(float(q) * G)): v for q, v in (e or dict(acc={}))['acc'].items() if float(q) < 1}); C = {}; old = len(pt)
    def f(k):
        if k not in pt:
            if not C: S = st.commission(name, seed); C.update(S=S, lost=st.losses(S['net'].T - S['net'].T0, S['net'].N, .05, seed))
            pt[k] = float(run_one(C['S'], C['lost'], 'colored', 'rule', k / G, b, seed)[0]['final'])
        return pt[k]
    while True:
        hi = min([k for k, v in pt.items() if v >= GOAL], default=G); lo = max([k for k in pt if k < hi], default=-1)
        if hi - lo <= 1: break
        if lo < 0: k = max(0, hi - (1 if len(pt) - old < 3 else 4 * (len(pt) - old)))
        elif len(pt) - old > 6: k = (lo + hi) // 2
        else: y0, y1 = lgt_(pt[lo]), lgt_(pt.get(hi, 99.97)); x = lo + (lgt_(GOAL) - y0) / max(y1 - y0, 1e-9) * (hi - lo); k = int(np.clip(np.ceil(x), lo + 1, hi - 1))
        f(k)
    return out('same99', key, dict(N=s['N'], D=s['D'], b=b, share=hi / G, fits=False, points={str(k): v for k, v in sorted(pt.items())})) + f' {hi}/{G} new runs {len(pt) - old}'


JOBS.update(same99=same99)

