"""Writes the rows of all result tables as LaTeX into FC_TAB (default: RESULTS/tables) and the numbers that the text quotes into values.json.
Run after figures/draw_all.py, because fig6_law.py saves the summary of the study on the identity entropy.  python make_tables.py"""
import os, sys, json, numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures'))
from load import *
G = (os.environ.get('FC_TAB') or os.path.join(RES, 'tables')) + '/'; os.makedirs(G, exist_ok=True); V = {}
NM_ = dict(heat='Heat meters', museum='Museums', work='Workplaces', school='School CO$_2$', valley='Alpine valley', snow='Snow basin', homes='Home power', traffic='Freeways')
f1 = lambda v: f'{v:.1f}'; f2 = lambda v: f'{v:.2f}'
def w(name, rows): open(G + name + '.tex', 'w').write('\n'.join(rows) + '\n')
def group(rows, best=False, fmt=f1):
    """rows [(head cells, values over networks)] with mean"""
    A = np.array([np.r_[v, np.mean(v)] for _, v in rows]); m = np.round(A, 2 if fmt is f2 else 1).max(0); out = []
    for (h, _), a in zip(rows, A): out.append(h + ' & ' + ' & '.join((f'\\textbf{{{fmt(x)}}}' if best and round(x, 2 if fmt is f2 else 1) == b and not np.isnan(x) else (fmt(x) if not np.isnan(x) else '')) for x, b in zip(a, m)) + ' \\\\')
    return out
eq = lambda c, b, key='final': np.array([np.mean(x) if len(x) else (100. if b >= {'work': 6, 'school': 6, 'valley': 6}.get(n, 7) else np.nan) for n, x in zip(ORDER, equal(c, b, key))])
MM = '\\MM{}'
# equal length
R = []
for b in (2, 3, 4, 5, 6): R += group([(f'{b} & colored', eq('colored', b)), (f' & random', eq('random', b))]) + (['\\addlinespace'] if b < 6 else [])
w('equal', R); c5, r5 = eq('colored', 5), eq('random', 5); V.update(fmin=f1(((100 - r5) / (100 - c5)).min()), fmax=f1(((100 - r5) / (100 - c5)).max())); print('errors at 5 bits, ratio', np.round((100 - r5) / (100 - c5), 2))
# 2 bytes, all methods
F4 = four_bits(); est = [m for m in EST]; est.sort(key=lambda m: -F4[m].mean()); o0 = frames_('ours', 0.).mean(1)
rows = [(MM, o0), ('Random codes, our decoder', eq('random', 4))] + [('Random codes, ' + {'neural': 'our model', 'linker': 'linking by content'}.get(m, EST[m]), F4[m].mean(1)) for m in est] + [('Correlation reuse', F4['spatial'].mean(1)), ('Constant random tag', F4['static'].mean(1)), ('Truncated address', F4['truncated'].mean(1))]
w('four', group(rows))
# frames
RVL = lambda q, now=False: np.array([[js('rival', f'{n}_{k}')[('now ' if now else '') + str(q)] for k in (0, 1, 2)] for n in ORDER]) if q != .25 else fact('random', 'step', 'now' if now else 'final')
K = [('ours', MM), ('ours_now', MM + ', immediate'), ('rival', 'Event-triggered, our decoder'), ('surprise', 'Event-triggered address'), ('periodic', 'Periodic address')]; R = []; FR_ = lambda k, q: RVL(q) if k == 'rival' else frames_(k, q)
for q, s in ((.125, '2.125'), (.25, '2.25'), (.5, '2.5')): R += group([((s if i == 0 else '') + ' & ' + l, FR_(k, q).mean(1)) for i, (k, l) in enumerate(K)]) + (['\\midrule'] if q < .5 else [])
w('frames', R); M = lambda k, q: FR_(k, q).mean(); Hm = json.load(open(RES + '/harm.json')); g = lambda n, *k: np.mean([Hm[f'{n}_{s}'][k[0]][k[1]] for s in range(3)])
T = [('2.125', *[M(k, .125) for k in ('surprise', 'rival', 'ours')]), ('2.25', *[M(k, .25) for k in ('surprise', 'rival', 'ours')]), ('2.5', *[M(k, .5) for k in ('surprise', 'rival', 'ours')]),
     '\\midrule', ('2.25, immediate decision', M('surprise', .25), RVL(.25, True).mean(), M('ours_now', .25)), ('2.25, least accurate network', *[FR_(k, .25).mean(1).min() for k in ('surprise', 'rival', 'ours')])]
w('main_frames', [t if isinstance(t, str) else t[0] + ' & ' + ' & '.join(f1(x) for x in t[1:]) + ' \\\\' for t in T])
c_, r_ = 100 - fact('colored', 'rule').mean(1), 100 - fact('random', 'rule').mean(1); q7 = [i for i, n in enumerate(ORDER) if n != 'heat']; print('errors random / colored at one long frame in four', (r_ / c_).round(2))
V.update(ours225=f1(M('ours', .25)), eventown=f1(M('surprise', .25)), sdmax=f1(frames_('ours', .25).std(1, ddof=1).max()), cmin=f1((r_ / c_)[q7].min()), cmax=f1((r_ / c_)[q7].max())); print('ratio at the three sizes', [round((100 - M('rival', q)) / (100 - M('ours', q)), 2) for q in (.125, .25, .5)], 'ours better', [(FR_('ours', q).mean(1) > RVL(q).mean(1)).sum() for q in (.125, .25, .5)])
# factorial
CH = (('rule', 'rule of the device'), ('step', 'change only'), ('turn', 'regular intervals')); w('factorial', group([(f'{c if i == 0 else ""} & {l}', fact(c, h).mean(1)) for c in ('colored', 'random') for i, (h, l) in enumerate(CH)])); V.update(eventfull=f1(fact('random', 'step').mean()))
# tests
def test(l, a, b):
    a, b = a.mean(1) if a.ndim > 1 else a, b.mean(1) if b.ndim > 1 else b; k = np.abs(a - b) >= .05; p = wilcoxon(a[k], b[k]).pvalue; return f'{l} & {np.mean(a - b):.1f} & {(a[k] > b[k]).sum()} of {k.sum()} & {p:.4f} \\\\'
w('tests', ['\\multicolumn{4}{@{}l}{\\textit{One long frame in four}} \\\\', test('Event-triggered, our decoder', frames_('ours', .25), RVL(.25)), test('Event-triggered address', frames_('ours', .25), frames_('surprise', .25)), test('Periodic address', frames_('ours', .25), frames_('periodic', .25)), test('Random codes, same rule and decoder', fact('colored', 'rule'), fact('random', 'rule')), '\\midrule', '\\multicolumn{4}{@{}l}{\\textit{Frames of 2 bytes}} \\\\', test('Random codes, our decoder', o0, eq('random', 4)), test('Random codes, our model', o0, F4['neural']), test('Random codes, SuperGlue', o0, F4['superglue']), '\\midrule', '\\multicolumn{4}{@{}l}{\\textit{Tags of 5 bits}} \\\\', test('Random codes, our decoder', c5, r5)])
# harm
UN = dict(heat='kWh', museum='\\textdegree C', work='\\textdegree C', school='ppm', valley='\\textdegree C', snow='\\textdegree C', homes='(log$_{10}$)', traffic='mile/h')
w('harm', [f"{NM_[n]} & {g(n, 'ours', 'acc'):.2f} & {g(n, 'ours', 'strict'):.2f} & {g(n, 'ours', 'big'):.2f} & {g(n, 'ours', 'mae'):.{1 if n in ('heat','school') else 4 if n in ('museum',) else 3}f} {UN[n]} & {g(n, 'ours', 'change'):.{1 if n in ('heat','school') else 2}f} {UN[n]} \\\\" for n in ORDER])
rel = {n: 100 * g(n, 'ours', 'mae') / g(n, 'ours', 'change') for n in ORDER}; print('error of the series / mean change between two reports (%)', {k: round(v, 2) for k, v in rel.items()})
V.update(strict225=f1(np.mean([g(n, 'ours', 'strict') for n in ORDER])))
# robustness
Q = {n: js('robust', f'{n}_0') for n in ORDER}; RL = {n: js('rivalloss', f'{n}_0') for n in ORDER}
GP = {n: js('gaps', f'{n}_0') for n in ORDER}
if all(Q.values()) and all(GP.values()):
    fr = lambda n, k: next(r for r in js('frames', f'{n}_0')['rows'] if r['share'] == .25)[k]; R = []
    for p in (0., .05, .1, .2, .3, .4): R += group([(f'{100 * p:.0f}\\% & {MM}', [fr(n, 'ours') if p == .05 else GP[n][f'loss {p} 6']['settled'] if p > .05 else Q[n][f'loss {p}']['settled'] for n in ORDER]), (' & Event-triggered, our decoder', [RL[n][f'loss {p}']['settled'] for n in ORDER]), (' & Event-triggered address', [fr(n, 'surprise') if p == .05 else Q[n][f'loss {p}']['event'] for n in ORDER])]) + ['\\addlinespace']
    R += group([(f'{100 * p:.0f}\\%, bursts & {MM}', [GP[n][f'burst {p} 6']['settled'] for n in ORDER]) for p in (.1, .3)], best=False); w('loss', R); V['loss40'] = f1(np.mean([GP[n]['loss 0.4 6']['settled'] for n in ORDER]))
    MB = json.load(open(RES + '/moves_base.json')); w('moves', [f"{NM_[n]} & {MB[n][0]:.1f} & {Q[n]['moved']['moved']:.1f} & {MB[n][2]:.1f} & {Q[n]['moved']['others']:.1f} \\\\" for n in ORDER]); w('threshold', [f"{NM_[n]} & {100 * Q[n]['installation constant']['long']:.1f} & {Q[n]['installation constant']['settled']:.1f} \\\\" for n in ORDER])
I = {(n, d): js('install', f'{n}_{d}_0') for n in ORDER for d in (7, 14, 60)}
if all(I.values()): w('install', [f"{NM_[n]} & " + ' & '.join(f1(I[n, d]['final']) for d in (7, 14, 60)) + ' \\\\' for n in ORDER])
mo = js('months', 'year_0')
if mo: w('months', ['Acc. (\\%) & ' + ' & '.join(f2(a) for a, _ in mo['rows']) + ' \\\\', 'Long (\\%) & ' + ' & '.join(f'{100 * b:.0f}' for _, b in mo['rows']) + ' \\\\'])
# widths
Wd = {n: js('widths', f'{n}_0') for n in ORDER}
if all(Wd.values()):
    R = []
    for q in (.25, .5):
        for i, b in enumerate((2, 3, 4, 5)):
            v = [next(r['ours'] for r in js('frames', f'{n}_0')['rows'] if r['share'] == q) if b == 4 else next(r['final'] for r in Wd[n]['rows'] if r['b'] == b and r['q'] == q) for n in ORDER]
            R.append((('one in four' if q == .25 else 'one in two') if i == 0 else '') + f' & {b} & ' + ' & '.join(f1(x) for x in v) + f' & {np.mean(v):.1f} \\\\')
        if q == .25: R += ['\\midrule']
    w('widths', R)
# parts
P = {n: js('parts2', f'{n}_0') for n in ORDER}
if all(P.values()):
    L = [(l, [P[n]['full'] - P[n][k] for n in ORDER]) for k, l in (('no size evidence', 'Frame size as evidence'), ('no exclusion', 'One sender per message'), ('no recovery', 'Recovery after wrong assignments'), ('no smoothing', 'Delay of 12 slots$^{a}$'), ('one table', 'New table in each slot'), ('one range', 'Codes by reading range'), ('no shared change', 'Shared change as input'))]
    a = fact('colored', 'rule')[:, 0]; L += [('Colored codes', a - fact('random', 'rule')[:, 0]), ('Density and offset', a - fact('colored', 'step')[:, 0]), ('Rule of the device', a - fact('colored', 'turn')[:, 0])]; L.sort(key=lambda t: -np.mean(t[1])); mi = lambda x: f'{x:.1f}'.replace('-0.0', '0.0').replace('-', '$-$')
    w('parts', [l + ' & ' + ' & '.join(mi(x) for x in v) + f' & {mi(np.mean(v))} \\\\' for l, v in L]); s1, s2 = (np.mean([P[n][k][11] for n in ORDER]) for k in ('streak short one', 'streak short')); print('messages in series of 12 or more wrong assignments (%), one table and new table in each slot', round(s1, 2), round(s2, 2)); print('parts', [(l, round(float(np.mean(v)), 2)) for l, v in L])
# law
if os.path.exists(RES + '/law_summary.json'):
    J = json.load(open(RES + '/law_summary.json')); V.update(nlaw=str(J['n']), rhoH=f2(J['rhoH25']), rhoN=f2(J['rhoN25']), rhoH0=f2(J['rhoH0']), rhoN0=f2(J['rhoN0']).replace('-', '$-$'), rhoH8=f2(J['rhoH8']), rhoN8=f2(J['rhoN8']), looH=f1(J['looH']), looN=f1(J['looN'])); c_ = []
    for c, k, b, N, H_, a0, a1, D in J['rows']: c_.append(f"{NM_[b]} & {dict(network='all sensors', size='fewer sensors' if N < 128 else 'more sensors', interval=(c[6:] + ' min') if k == 'interval' else '', two='two quantities')[k]} & {N} & {H_:.2f} & {a0:.1f} & {a1:.1f}")
    h = (len(c_) + 1) // 2; w('cond', [a + ' & ' + (c_[h + i] if h + i < len(c_) else ' & & & & ') + ' \\\\' for i, a in enumerate(c_[:h])])
    if all(js('sizes', f'{c}_0') for c in ('homesN512', 'homesN256', 'trafficN256', 'homesN64', 'homesN32', 'trafficN64', 'trafficN32')):
        R = []
        for n, Ns in (('homes', (32, 64, 128, 256, 512)), ('traffic', (32, 64, 128, 256))):
            for N in Ns:
                if N == 128: F = js('frames', f'{n}_0')['rows']; v = [next(r['ours'] for r in F if r['share'] == q) for q in (0., .125, .25, .5)] + [js('sizes', f'{n}_0')['0.75']]
                else: a_, b_ = js('conditions', f'{n}N{N}_0'), js('sizes', f'{n}N{N}_0'); v = [a_['0.0'], b_['0.125'], a_['0.25'], b_['0.5'], b_['0.75']]
                R.append((NM_[n] if N == 32 else '') + f' & {N} & ' + ' & '.join(f1(x) for x in v) + f" & {J['bytesN'][n][str(N)]:.2f} \\\\")
        w('sizes', R)
T = js('scale', 'timing2'); w('certainty', [f"{NM_[n]} & " + ' & '.join(f"{RL[n]['certainty'][k]['errors']:.0f}" for k in ('0.05', '0.1', '0.2')) + ' \\\\' for n in ORDER if n != 'heat'])
if T: w('time', [NM_[n] + ' & ' + ' & '.join(f"{T[f'{n}_{N}']:.0f}" if f'{n}_{N}' in T else '' for N in (32, 64, 128, 256, 512)) + ' \\\\' for n in ('heat', 'museum', 'homes', 'traffic')])
V['enocean'] = f'{100 * 30 / 72:.1f}'; V['enoceanshort'] = f'{100 * 6 / 48:.1f}'
if os.path.exists(RES + '/strict_summary.json'):
    fm = lambda v: f'{v:.2f}'; SS = json.load(open(RES + '/strict_summary.json')); assert SS['nets'] == list(ORDER) and SS['below'] and not SS['bracket_failures']; O_, T_, E_ = np.array(SS['mean']), np.array(SS['limit99']), np.array(SS['same_mean']); R = []; tr = lambda r: ', '.join(f'{x:.3f}' for x in r[:-1]) + f', and {r[-1]:.3f}'; V.update(idstrict=f2(SS['ours']), idstrictu=f2(SS['unique99']), idsrep=tr(SS['reps']), idsspread=f2(SS['spread']), idsame=f2(SS['same_ours']), idsamerep=tr(SS['same_reps']), ulong=f2(100 * SS['unique_long_difference']), ustrict=f2(SS['unique_strict_difference']))
    ro = lambda a, b: ' & '.join('fits' if t == 0 else fm(v) for v, t in zip(a[:, b], T_[:, b]))
    for b in range(7): R += [f"{b} & {MM} & " + ro(O_, b) + f' & {O_[:, b].mean():.2f} \\\\', ' & Unique & ' + ro(T_, b) + f' & {T_[:, b].mean():.2f} \\\\', f" & {MM}, equal reading accepted$^{{a}}$ & " + ro(E_, b) + f' & {E_[:, b].mean():.2f} \\\\'] + (['\\addlinespace'] if b < 6 else [])
    w('cost', R)
    NA = dict(heat=('$10^6$ kWh, 1 kWh', 20), museum=('$-20$ to 80 \\textdegree C, 0.1 \\textdegree C', 10), work=('$-20$ to 80 \\textdegree C, 0.1 \\textdegree C', 10), school=('5000 ppm, 1 ppm', 13), valley=('$-40$ to 85 \\textdegree C, 0.1 \\textdegree C', 11), snow=('$-40$ to 85 \\textdegree C, 0.1 \\textdegree C', 11), homes=('5 decades, 0.02 (log$_{10}$)', 8), traffic=('100 mile/h, 0.1 mile/h', 10)); R = []; dd = []
    for i, n in enumerate(ORDER): rb = NA[n][1]; sb = -rb % 8; R.append(f"{NM_[n]} & {NA[n][0]} & {rb} & {sb} & {'fits' if T_[i, sb] == 0 else fm(T_[i, sb])} & {'fits' if T_[i, sb] == 0 else fm(O_[i, sb])} \\\\"); dd.append((n, sb, round(O_[i, sb], 2), round(T_[i, sb], 2)))
    SH = json.load(open(RES + '/shortened.json')); R2 = []; OU = lambda n, b: O_[ORDER.index(n), b]; SM = lambda n, b: np.mean([z[n][b]['long'] for z in SH['cost3']])
    for b in range(7): R2 += group([(f'{b} & Full reading (\\MM{{}})', [OU(n, b) for n in ORDER]), (' & Shortened reading', [SM(n, b) for n in ORDER])], best=False, fmt=f2) + (['\\addlinespace'] if b < 6 else [])
    w('short', R2); V['idshort'] = f2(np.mean([SM(n, b) for n in ORDER for b in range(8)])); V['shortacc'] = f'{np.floor(10 * min(v["acc"] for y in SH["cost3"] for z in y.values() for v in z)) / 10:.1f}'
    w('arrival', [l + ' & ' + ' & '.join(f1(SH['arrival'][f'{k} {j}']) for j in (.02, .1, 1., 10., 100.)) + ' \\\\' for k, l in ((1, 'Equally spaced'), (0, 'Random'))])
    w('natural', R)

w('hours', [f"{int(r[0])}--{int(r[0]) + 3} & " + ' & '.join(f1(x) for x in r[1:]) + ' \\\\' for r in json.load(open(RES + '/hours_traffic.json'))])
EW = json.load(open(RES + '/entropy_wt.json')); TX = json.load(open(RES + '/ties/extra.json')); w('entropy', [f"{NM_[n]} & {EW[n]['N']} & {np.log2(EW[n]['N']):.2f} & {EW[n]['H1']:.2f} & {EW[n]['H2']:.2f} & {js('ties', n + '_0')['ties']:.2f} \\\\" for n in ORDER]); V.update(snowH=f2(EW['snow_one']['H1'] - TX['twoq snow_one']), snowA=f1(js('conditions', 'snow_one_0')['0.25'])); json.dump(V, open(G + 'values.json', 'w'), indent=1); print(V)
# further numbers in the text of the supplementary material
print('share of the 5 % most unusual changes with the full address (%)', {n: round(100 * float(np.mean([Hm[f'{n}_{s}']['long_big'] for s in range(3)])), 1) for n in ORDER})
print('largest difference between the shares of long frames among sent and received messages (points)', round(100 * max(abs(h['long_sent'] - h['long_received']) for h in Hm.values()), 3))
print('event-triggered address, random tags with the chain decoder instead of data association', round(float(np.mean([[next(r['surprise_chain'] for r in d['rows'] if r['share'] == .25) for d in reps('frames', n)] for n in ORDER])), 2))
print('heat meters, tags of 2 and 3 bits in the three repetitions', [(r['codes'], r['b'], round(r['final'], 2)) for d in reps('fixedcmp', 'heat') for r in d['rows'] if r['b'] < 4])
print('threshold from the installation period for the required share, 4 free bits', {n: (q['share'], round(q['long'], 3), round(q['strict'], 1)) for n in ORDER for q in [js('strictinst', f'{n}_4_0')] if q})
DN = ('hospital', 'freiburg', 'co2', 'load')
if js('design', 'load_base'):
    print('design networks, one long frame in four', {n: {k: round(js('design', f'{n}_{k}')['settled'], 2) for k in ('base', 'average_density', 'exponent_1', 'exponent_2', 'recovery_half', 'alternations_5', 'candidates_24')} for n in DN})
    print('design networks, longest gap of 6 slots against 3', {n: {k[:-2]: round(q[k]['settled'] - q[k[:-1] + '3']['settled'], 2) for k in q if k.endswith(' 6')} for n in DN for q in [js('gaps', f'{n}_0')]})
