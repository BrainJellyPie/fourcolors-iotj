"""Errors with one long frame in four against the identity entropy and the number of sensors, and average frame for 99 % true senders."""
from load import *
H = 2.20; fig = plt.figure(figsize=(W, H)); y0, h = .33, H - .33 - .13
TI = js('ties', 'extra') or {}
SS = json.load(open(f'{RES}/strict_summary.json')); EW = json.load(open(f'{RES}/entropy_wt.json'))
def entropy(c):
    t = js('ties', f'{c}_0')['ties'] if c in ORDER else TI.get('scale {}_{}_0'.format(*c.split('N')), 0) if 'N' in c else TI.get(f'twoq {c}', 0) if c.endswith('_two') else TI.get(f'interval {c[:6]}_{c[6:]}_0', 0)
    return max(EW[c]['H1'] - t, 0)
CO = list(ORDER) + ['homesN32', 'homesN64', 'homesN256', 'homesN512', 'trafficN32', 'trafficN64', 'trafficN256', 'heatN32', 'museumN32'] + [f'valley{m}' for m in (1, 2, 5, 10, 30, 60)] + ['school_two', 'valley_two', 'snow_two']
base = lambda c: next(n for n in ORDER if c.startswith(n)); kind = lambda c: 'network' if c in ORDER else 'two' if c.endswith('_two') else 'size' if 'N' in c else 'interval'
def acc(c):
    if c in ORDER: R = js('frames', f'{c}_0')['rows']; f = lambda q: next(r['ours'] for r in R if r['share'] == q); return dict(N=js('frames', f'{c}_0')['N'], D=js('frames', f'{c}_0')['D'], **{'0.0': f(0.), '0.25': f(.25)})
    return js('conditions', f'{c}_0')
Z = [(c, entropy(c), acc(c)) for c in CO]; Z = [(c, e, z) for c, e, z in Z if z]; FL = .01; er = lambda v: np.maximum(100 - np.asarray(v, float), FL)
x = np.array([e for _, e, _ in Z]); E25 = er([z['0.25'] for *_, z in Z]); E0 = er([z['0.0'] for *_, z in Z]); lN = np.log2([z['N'] for *_, z in Z]); lo = lambda e: np.log10(e / (100 - e))
from scipy.stats import spearmanr
r2 = lambda a, b: np.corrcoef(a, b)[0, 1] ** 2; OUTV = dict(n=len(Z), rows=[(c, kind(c), base(c), z['N'], float(e), z['0.0'], z['0.25'], z['D']) for c, e, z in Z])
for k, e in (('25', E25), ('0', E0)): OUTV.update({f'rhoH{k}': float(spearmanr(x, e)[0]), f'rhoN{k}': float(spearmanr(lN, e)[0]), f'r2H{k}': float(r2(x, lo(e))), f'r2N{k}': float(r2(lN, lo(e)))})
bs = np.array([base(c) for c, *_ in Z]); k8 = [i for i, q_ in enumerate(Z) if kind(q_[0]) == 'network']; OUTV.update(rhoH8=float(spearmanr(x[k8], E25[k8])[0]), rhoN8=float(spearmanr(lN[k8], E25[k8])[0]))
for nm_, xx in (('looH', x), ('looN', lN)):
    d_ = [];
    for g_ in ORDER: t_ = bs == g_; A_ = np.polyfit(xx[~t_], lo(E25)[~t_], 1); d_ += list(np.abs(np.polyval(A_, xx[t_]) - lo(E25)[t_]))
    OUTV[nm_] = float(10 ** np.median(d_))
json.dump(OUTV, open(f'{RES}/law_summary.json', 'w')); print({k: v for k, v in OUTV.items() if k != 'rows'}); [print(r) for r in OUTV['rows']]
MK = dict(network=('o', 30, 'networks'), size=('s', 17, 'network size'), interval=('^', 21, 'interval'), two=('D', 15, 'two quantities')); YL = (FL * .7, 75); YT = ([.01, .1, 1, 10], ['0.01', '0.1', '1', '10'])
def scat(ax, xs, e):
    for k, (m, s, _) in MK.items(): i = [j for j, q in enumerate(Z) if kind(q[0]) == k]; ax.scatter(xs[i], e[i], marker=m, s=s, c=[NC[base(Z[j][0])] for j in i], ec='white', lw=.5, zorder=4 + (k == 'network'), clip_on=False)
xp = [.45, 2.33, 4.10, 6.04]; wp = [1.62, 1.28, 1.05, 1.06]
def panel(k, share=True): ax = fig.add_axes([xp[k] / W, y0 / H, wp[k] / W, h / H]); ax.set_yscale('log'); ax.set_ylim(*YL); ax.set_yticks(YT[0], YT[1] if k == 0 else []); ax.minorticks_off(); ax.grid(axis='y', color=RULE, lw=.5); ax.set_axisbelow(True); letter(ax, 'abcd'[k], dx={0: -.42, 2: -.38}.get(k, -.14), dy=.98); return ax
ax = panel(0); scat(ax, x, E25); g = np.linspace(-.1, x.max() * 1.05, 80); sl, ic = np.polyfit(x, lo(E25), 1); y = 100 / (1 + 10 ** -(sl * g + ic)); ax.plot(g, y, color=NAVY, lw=1.4, zorder=2); ax.set_xlim(-.18, x.max() * 1.05); ax.set_xlabel('Identity entropy (bits)'); ax.set_ylabel('Errors (%)', labelpad=1)
for k, (m, s, t) in enumerate(MK.values()): ax.scatter([.50], [.33 - .085 * k], marker=m, s=16, color=STONE, transform=ax.transAxes, zorder=6); ax.text(.545, .327 - .085 * k, t, transform=ax.transAxes, va='center', fontsize=FS, bbox=dict(fc='white', ec='none', pad=.2))
ax.text(.03, .93, f'ρ = {OUTV["rhoH25"]:.2f}', transform=ax.transAxes, fontsize=FS, color=NAVY)
ax = panel(1); scat(ax, lN, E25); ax.set_xlim(4.8, 9.2); ax.set_xticks([5, 6, 7, 8, 9], ['32', '64', '128', '256', '512']); ax.set_xlabel('Number of sensors'); ax.text(.97, .06, f'ρ = {OUTV["rhoN25"]:.2f}', transform=ax.transAxes, ha='right', fontsize=FS, color=NAVY, bbox=dict(fc='white', ec='none', pad=.5), zorder=7)
# c: number of sensors, average frame for 99 %
ax = panel(2); ax.set_yscale('linear'); ax.set_ylim(1.96, 3.12); ax.set_yticks([2, 2.25, 2.5, 2.75, 3], ['2', '', '2.5', '', '3']); BN = {}
gN = np.logspace(np.log10(32), np.log10(512), 60); ax.plot(gN, 2.99 - 16 / gN, color=INK, lw=1.3, ls=(0, (3, 1.8)))
for n, Ns in (('heat', (32, 128)), ('museum', (32, 128)), ('homes', (32, 64, 128, 256, 512)), ('traffic', (32, 64, 128, 256))):
    v = [2 + js('strict99', f'{n}_4_0' if N == 128 else f'{n}N{N}_4_0')['share'] for N in Ns]; BN[n] = dict(zip(Ns, np.round(v, 2).tolist())); ax.plot(Ns, v, color=NC[n], lw=1.7, marker=NM[n], ms=4.6 * MS[n], mec='white', mew=.5, clip_on=False, zorder=4 - (n == 'heat'))
print('average bytes for 99 % against the number of sensors', BN); OUTV['bytesN'] = {k: {str(a): b for a, b in v.items()} for k, v in BN.items()}
ax.set_xscale('log', base=2); ax.set_xticks([32, 128, 512], ['32', '128', '512']); ax.minorticks_off(); ax.set_xlim(28, 580); ax.set_xlabel('Number of sensors'); ax.set_ylabel('Bytes for 99%', labelpad=1); ax.text(550, 3.055, 'unique address', fontsize=FS, va='center', ha='right')
# d: average frame for 99 %
ax = fig.add_axes([xp[3] / W, y0 / H, wp[3] / W, h / H]); T = {}
for k, n in enumerate(ORDER):
    T[n] = 2 + float(np.array(SS['mean'])[ORDER.index(n), 4]); lim = 2.99 - 16 / js('frames', f'{n}_0')['N']; ax.plot([2, 3], [k, k], color=RULE, lw=4.6, solid_capstyle='butt', zorder=1); ax.plot([2, T[n]], [k, k], color=shade(NC[n], .45), lw=4.6, solid_capstyle='butt', zorder=2); ax.scatter(T[n], k, marker=NM[n], s=30 * MS[n] ** 2, color=NC[n], ec='white', lw=.5, zorder=4, clip_on=False); ax.plot([lim, lim], [k - .32, k + .32], color=INK, lw=1.6, zorder=5)
OUTV['bytes99'] = T; json.dump(OUTV, open(f'{RES}/law_summary.json', 'w')); print('average bytes for 99 %', {k: round(float(v), 2) for k, v in T.items()}); ax.set_ylim(7.6, -.6); ax.set_yticks(range(8), [NAMES[n].replace('Museum stores', 'Museums').replace('Alpine valley', 'Valley').replace('Snow basin', 'Snow').replace(' CO$_2$', '').replace('Heat meters', 'Heat').replace('Home power', 'Homes').replace('Workplaces', 'Work') for n in ORDER]); ax.tick_params(axis='y', length=0); ax.set_xticks([2, 2.5, 3], ['2', '2.5', '3']); ax.set_xlim(1.92, 3.05); ax.spines['left'].set_visible(False); ax.set_xlabel('Bytes for 99%'); letter(ax, 'd', dx=-.60, dy=.98)
save(fig, 'fig6_law')
