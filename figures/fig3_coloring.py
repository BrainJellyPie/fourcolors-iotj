"""Colored against random tags of equal length, same decoder (errors on a log axis)."""
from load import *


def fano(H, b, N):
    """Smallest share of errors that Proposition 1 allows for tags with b bits."""
    g = np.maximum(np.asarray(H) - b, 0); p = np.linspace(1e-9, 1 - 1 / N, 4000); h = -p * np.log2(p) - (1 - p) * np.log2(1 - p) + p * np.log2(N - 1); return np.interp(g, h, p)


BB = (4, 5, 6); EW = json.load(open(f'{RES}/entropy_wt.json'))
L4 = lambda p: np.log10(np.clip(100 - np.asarray(p, float), .035, 100)); TOP = np.log10(.022); BOT = np.log10(88.)       # share of wrong assignments; the axis starts at the top with many errors
H = 2.62; fig = plt.figure(figsize=(W, H)); l, r, t, b, gx, gy = .50, .05, .17, .32, .165, .315; w = (W - l - r - 3 * gx) / 4; h = (H - t - b - gy) / 2; F = []
for k, n in enumerate(ORDER):
    i, j = divmod(k, 4); ax = fig.add_axes([(l + j * (w + gx)) / W, (H - t - (i + 1) * h - i * gy) / H, w / W, h / H]); d = reps('fixedcmp', n); D, N = d[0]['D'], d[0]['N']; B = [b_ for b_ in BB if b_ < D]
    x = np.linspace(BB[0] - .3, D + .3, 400); e = fano(max(EW[n]['H2'] - js('ties', f'{n}_0')['ties'], 0), x, N); ub = np.where(e < 3.5e-4, TOP, L4(100 * (1 - e))); ax.fill_between(x, ub, TOP - .2, fc='#F3EEE2', ec='#CFC6B2', hatch='////', lw=0, zorder=1); ax.plot(x, ub, color=STONE, lw=.9, zorder=2)
    Y = {}
    for c, col, m, ls, z in (('random', SLATE, 's', (0, (3, 1.6)), 3), ('colored', BRICK, 'o', '-', 5)):
        v = np.array([np.mean([next((q['final'] for q in s['rows'] if q['codes'] == c and q['b'] == b_), np.nan) for s in d]) for b_ in B]); Y[c] = v; ok = ~np.isnan(v)
        ax.plot(np.array(B)[ok].tolist() + [D], [L4(a) for a in v[ok]] + [TOP + .13], color=col, lw=2.0 if c == 'colored' else 1.4, ls=ls, zorder=z - .5); ax.plot(np.array(B)[ok], [L4(a) for a in v[ok]], color=col, lw=0, marker=m, ms=4.2 if c == 'colored' else 3.6, mfc=col if c == 'colored' else 'white', mec='white' if c == 'colored' else col, mew=.5 if c == 'colored' else .9, zorder=z)
    q = B.index(5); f = (100 - Y['random'][q]) / max(100 - Y['colored'][q], 1e-9); F.append((n, round(float(f), 2), round(float(100 - Y['random'][q]), 3), round(float(100 - Y['colored'][q]), 3)))
    ax.scatter([D], [TOP + .13], marker='*', s=44, color=INK, zorder=7, clip_on=False)
    ax.set_xlim(BB[0] - .3, D + .3); ax.set_ylim(TOP, BOT); ax.set_xticks(range(BB[0], D + 1)); ax.set_yticks(np.log10([.1, 1, 10, 50]), ['0.1', '1', '10', '50'] if j == 0 else []); ax.grid(axis='y', color=RULE, lw=.5, zorder=0); ax.set_axisbelow(True)
    if min(100 - Y['random'][q], 9) > .02 and f > 1: ax.text(D + .22, BOT - .28, f'errors ÷ {f:.1f}', ha='right', va='top', fontsize=FS, color='#7C2318', bbox=dict(fc='white', ec='none', pad=.4), zorder=6)
    head(ax, NAMES[n].replace('Museum stores', 'Museums')); ax.text(1, 1.03, f'{N} sensors', transform=ax.transAxes, ha='right', va='bottom', fontsize=FS, color=DIM)
    if i == 1: ax.set_xlabel('Tag bits in each frame')
    letter(ax, 'abcdefgh'[k], dx=-.115 if j else -.29, dy=1.0)
    if k == 0:
        for s, c, m, y, sty in (('colored', BRICK, 'o', .88, '-'), ('random', '#3B658F', 's', .72, (0, (3, 1.6)))): ax.plot([.295, .37, .445], [y] * 3, marker=m, markevery=[1], ms=3.8, lw=1.5, ls=sty, color=c, mfc='white' if m != 'o' else c, transform=ax.transAxes, clip_on=False, zorder=8); ax.text(.47, y, s, transform=ax.transAxes, va='center', fontsize=FS, color=c, bbox=dict(fc='white', ec='none', pad=.4), zorder=7)
        ax.scatter([.37], [.56], marker='*', s=44, color=INK, transform=ax.transAxes, zorder=8); ax.text(.47, .555, 'unique address', transform=ax.transAxes, va='center', fontsize=FS, bbox=dict(fc='white', ec='none', pad=.4), zorder=7)
fig.text(.005, .5, 'Errors (%)', rotation=90, va='center', ha='left', fontsize=FM_); print('errors at 5 bits (factor, random, colored)', F)
save(fig, 'fig3_coloring')
