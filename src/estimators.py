"""Frames of 2 bytes with random or constant tags and other estimators (Table S-V)."""
from common import *
WHICH = ['truncated', 'static', 'spatial', 'jpda', 'mht', 'var', 'gbm', 'itransformer', 'patchtst', 'timemixer', 'neural', 'linker', 'superglue', 'gumbel', 'mt3']


def estimators(a):
    """All estimators for one network and one repetition; the tags have 4 bits."""
    name, seed = a; key = f'main_{name}_{seed}'; b = 4; R = load_('main', key) or {}
    if all(f'{w}|{b}' in R for w in WHICH): return f'main {key}'
    S = st.commission(name, seed); n = S['net']; Tt = n.T - n.T0; N = n.N; lost = st.losses(Tt, N, .05, seed); P = bl.Predictors(n, seed); cache = {}; hop = tags.Hopping(n, b, Tt, seed)

    def get(k):
        if k not in cache: cache[k] = (P.neural(S['sm']) if k == 'neural' else getattr(P, k)() if k in ('last', 'ar', 'var', 'gbm') else P.deep(k) if k in ('itransformer', 'patchtst', 'timemixer') else bl.linker(n, seed) if k == 'linker' else bl.fit_matcher(n, S['sm'], k, seed))
        return cache[k]

    def put(w, now, settled=None):
        s0 = 100 * score(n, now, lost)[0]; R[f'{w}|{b}'] = dict(now=s0, settled=s0 if settled is None else 100 * score(n, settled, lost)[0]); out('main', key, R)
    for w in WHICH:
        if f'{w}|{b}' in R: continue
        if w == 'truncated': put(w, bl.track(n, tags.static(n, b, seed, 'truncated'), lost, get('last'), 'greedy'))
        elif w == 'static': put(w, bl.track(n, tags.static(n, b, seed), lost, get('ar'), soft=True))
        elif w == 'spatial': put(w, bl.track(n, tags.spatial(n, b, seed), lost, get('neural')))
        elif w == 'jpda': put(w, bl.track(n, hop, lost, get('ar'), soft=True))
        elif w == 'mht': put(w, *bl.mht(n, hop, lost, get('ar')))
        elif w in ('linker', 'superglue', 'gumbel', 'mt3'): put(w, bl.track(n, hop, lost, scorefun=get(w)))
        else: put(w, bl.track(n, hop, lost, get(w)))
    return f'main {key} done'


JOBS.update(estimators=estimators)
