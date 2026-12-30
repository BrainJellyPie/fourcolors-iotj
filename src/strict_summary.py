"""Collects the experiment with the true sender as the only correct answer: bytes per message for 99 % true senders, the limit of unique addresses for the same share, and the checks."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import json, np, RES, NETS
REP = (0, 1, 2); G = 64
js = lambda kind, key: json.load(open(f'{RES}/{kind}/{key}.json'))
C = {(n, b, s): js('strict99', f'{n}_{b}_{s}') for n in NETS for b in range(7) for s in REP}; N = {n: C[n, 0, 0]['N'] for n in NETS}; D = {n: C[n, 0, 0]['D'] for n in NETS}
A = np.array([[[C[n, b, s]['share'] for b in range(7)] + [0.] for n in NETS] for s in REP]); lim = lambda a: np.array([[max(0., a - 2. ** b / N[n]) if b < D[n] else 0. for b in range(8)] for n in NETS]); L99, L1 = lim(.99), lim(1.)
# every entry has to be bracketed by two simulated shares: at least 99 % at the share, less than 99 % one step below
bad = []; low = 100.
for k, c in C.items():
    if c['fits']: continue
    h = round(c['share'] * G); p = c['points']
    if h < G:
        if p[str(h)]['strict'] < 99: bad.append(k)
        low = min(low, p[str(h)]['strict'])
    if h > 0 and p[str(h - 1)]['strict'] >= 99: bad.append(k)
# one criterion, one number of messages: the tested points at shares of 1/16 have to reproduce the accuracy that was stored before
d = [abs(v['same'] - e['acc'][str(int(q) / G)]) for (n, b, s), c in C.items() for e in [js('extra99', f'{n}_{b}_{s}')] for q, v in c['points'].items() if str(int(q) / G) in e['acc']]
above = [k for k, c in C.items() if not c['fits'] for q, v in c['points'].items() if int(q) > round(c['share'] * G) and v['strict'] < 99]
# the same search for the accuracy that also accepts a sensor with the same reading
M = {k: js('same99', '{}_{}_{}'.format(*k)) for k in C}; B = np.array([[[M[n, b, s]['share'] for b in range(7)] + [0.] for n in NETS] for s in REP])
for k, c in M.items():
    if c['fits']: continue
    h = round(c['share'] * G); p = c['points']
    if (h < G and p[str(h)] < 99) or (h > 0 and p[str(h - 1)] >= 99): bad.append(('same',) + k)
U = [js('unique', f'{n}_{s}') for n in NETS for s in REP]; u = [(r['long'], r['strict'], max(0., r['goal'] - 2. ** r['b'] / o['N']), 100 * r['goal']) for o in U for r in o['rows']]; F = [js('strictfull', f'{n}_{s}') for n in NETS for s in REP]
S = dict(nets=NETS, N=N, D=D, shares=A.tolist(), mean=A.mean(0).tolist(), limit99=L99.tolist(), limit100=L1.tolist(), ours=float(A.mean()), reps=A.mean((1, 2)).tolist(), unique99=float(L99.mean()), unique100=float(L1.mean()), spread=float(np.ptp(A, axis=0).max()), below=bool((A[:, :, :7][:, L99[:, :7] > 0] < L99[:, :7][L99[:, :7] > 0][None]).all()), smallest_gain=float((L99[None] - A)[:, L99 > 0].min()), bracket_failures=[list(map(str, k)) for k in bad], lowest_strict=low, larger_share_not_sufficient=[list(map(str, k)) for k in above], same_shares=B.tolist(), same_mean=B.mean(0).tolist(), same_ours=float(B.mean()), same_reps=B.mean((1, 2)).tolist(), same_never_above_strict=bool((B <= A + 1e-9).all()),
         same_points=len(d), same_largest_difference=float(max(d)) if d else None, unique_long_difference=float(max(abs(a - b) for a, _, b, _ in u)), unique_strict_difference=float(max(abs(b - c) for _, b, _, c in u)), all_long_strict_min=float(min(f['strict'] for f in F)))
json.dump(S, open(f'{RES}/strict_summary.json', 'w'), indent=1)
print({k: v for k, v in S.items() if k not in ('shares', 'mean', 'limit99', 'limit100', 'same_shares', 'same_mean')}); print(np.round(A.mean(0), 2)); print(np.round(L99, 2)); print(np.round(B.mean(0), 2)); print('range', np.round(np.ptp(A, axis=0), 3))
