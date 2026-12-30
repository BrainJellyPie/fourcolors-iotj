"""Frames of whole bytes: 2 bytes (12-bit reading + 4-bit tag) or 3 bytes (reading + unique address), at equal average size for all methods."""
from common import *


class ShortOrAddress:
    """A random 4-bit tag that changes in each slot, or the unique address in the frames chosen by `kind`."""
    variable = False

    def __init__(s, net, share, Tt, seed, kind='surprise', b=4):
        s.net, s.b, s.D = net, b, int(np.ceil(np.log2(net.N))); N = net.N
        s.tab = np.random.default_rng(seed + 501).integers(0, 2 ** b, (Tt, N))
        if share <= 0: s.on = np.zeros((Tt, N), bool)
        else: s.on = tags.Sparse(net, share * s.D, Tt, kind).on

    def send(s, h, i, v, u):
        o = s.on[h, i]; return np.where(o, s.D, s.b), np.where(o, i, s.tab[h][i])

    def accepts(s, h, v, ln, code):
        i = np.arange(s.net.N)[:, None]; long = ln[None] == s.D
        return np.where(long, i == code[None], s.tab[h][:, None] == code[None])

    def length(s, Tt): return np.where(s.on[:Tt], s.D, s.b).astype(float)


def frames(a):
    """The method, the event-triggered address, and the periodic address for four shares of long frames.
    surprise_chain: event-triggered address with the same random tags and long frames, but with the chain decoder."""
    name, seed = a; key = f'{name}_{seed}'
    if have('frames', key): return key
    S = st.commission(name, seed); n = S['net']; Tt = n.T - n.T0; lost = st.losses(Tt, n.N, .05, seed); D = S['D']; ne = bl.Predictors(n, seed).neural(S['sm']); o = dict(N=n.N, D=D, rows=[])
    for q in (0., .125, .25, .5):
        if q == 0: tg = tags.Nested(n, S['cm'], S['tab'], D, S['ed'], [4], a=0.0)
        else: tg = tags.Nested(n, S['cm'], S['tab'], D, S['ed'], [4, D], a=0.0).meet(4 + q * (D - 4), lost)
        r = dec(S, tg, lost)[0]; L = tg.length(Tt)[~lost]; row = dict(share=q, real=float((L == D).mean()), ours=r['settled'], ours_now=r['now'])
        for kind in ('surprise', 'periodic'):
            if q == 0 and kind == 'periodic': continue
            rt = ShortOrAddress(n, q, Tt, seed, kind); got = bl.track(n, rt, lost, ne, soft=True); row[kind] = 100 * score(n, got, lost)[0]; row[kind + '_share'] = float((rt.length(Tt)[~lost] == D).mean())
            if kind == 'surprise': x = decode(n, S['sm'], rt, lost); row['surprise_chain'] = 100 * score(n, x['settled'], lost)[0]
        o['rows'].append(row)
    return out('frames', key, o)


JOBS.update(frames=frames)
