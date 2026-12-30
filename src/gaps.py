"""Longest gap that a chain can bridge, under heavy losses."""
from twosize import *


def gaps(a):
    """Accuracy for several longest gaps, loss rates and bursts."""
    name, seed, Gs, conds, tag = a; key = f'{name}_{seed}{tag}'
    if have('gaps', key): return key
    S = st.commission(name, seed); n = S['net']; Tt = n.T - n.T0; dev = nominal2(S, seed); o = {}
    for kind, p in conds:
        lost = st.losses(Tt, n.N, p, seed) if kind == 'loss' else bursts(Tt, n.N, p, 4, seed)
        for g in Gs:
            model.G = g; o[f'{kind} {p} {g}'] = dec(S, fresh(S, dev), lost, ploss=max(p, .01))[0]
        model.G = 3
    return out('gaps', key, o)


JOBS.update(gaps=gaps)
