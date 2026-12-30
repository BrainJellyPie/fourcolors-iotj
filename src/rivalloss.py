"""Random codes with the address after unusual changes and the complete decoder under losses; certainty of the decisions of the method."""
from twosize import *


def rivalloss(a):
    name, seed = a; key = f'{name}_{seed}'
    if have('rivalloss', key): return key
    S = st.commission(name, seed); n = S['net']; Tt = n.T - n.T0; l5 = st.losses(Tt, n.N, .05, seed); t0 = make(S, l5, 'random', 'step', .25, 4, seed); dev = float(t0.a[0]); o = {}
    tab = random_codes(n, S['D'], len(S['tab']), S['tab'].shape[2], seed)
    for p in (0., .05, .1, .2, .3, .4):
        lost = st.losses(Tt, n.N, p, seed); tg = tags.Nested(n, S['cm'], tab, S['D'], S['ed'], [4, S['D']], a=dev, crowd='none', offsets=0.)
        model.G = 6 if p >= .1 else 3; r = dec(S, tg, lost, ploss=max(p, .01))[0]; model.G = 3; o[f'loss {p}'] = dict(settled=r['settled'], long=share_long(tg, lost))
    r, x, ok, L = run_one(S, l5, 'colored', 'rule', .25, 4, seed); g = x['settled']; h, i = np.nonzero(g >= 0); c = x['conf'][h, i]; k = ok[h, g[h, i]]; j = ~np.isnan(k); c, k = c[j], k[j]; q = np.argsort(c)
    o['certainty'] = {str(f): dict(accuracy=100 * float(k[q[int(f * len(q)):]].mean()), errors=100 * float((1 - k[q[:int(f * len(q))]]).sum() / max((1 - k).sum(), 1))) for f in (0., .01, .02, .05, .1, .2)}; o['mean certainty'] = float(c.mean()); o['accuracy'] = float(k.mean())
    return out('rivalloss', key, o)


JOBS.update(rivalloss=rivalloss)
