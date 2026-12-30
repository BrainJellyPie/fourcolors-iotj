"""Losses, moves, short installations, long operation; one long frame in four, devices keep their setting."""
from load import *
H = 2.38; fig = plt.figure(figsize=(W, H)); y0, h = .41, H - .41 - .185; R = {n: js('robust', f'{n}_0') for n in ORDER}; R = {n: r for n, r in R.items() if r}; FR = {n: next(q for q in js('frames', f'{n}_0')['rows'] if q['share'] == .25) for n in R}
ws = [1.42, 1.12, 1.02, 1.02, 1.02]; gap = (W - .47 - .33 - sum(ws)) / 4; xs = [.47]
for a in ws[:-1]: xs.append(xs[-1] + a + gap)
Y = lambda v: lgt(np.clip(v, .5, 99.96)); LO, HI = Y(55.), 3.60; TK = (75, 90, 97, 99, 99.9); DA = (0, (3.2, 1.4)); key = dict(frameon=True, facecolor='white', edgecolor='none', framealpha=1, borderpad=.12, handlelength=1.6)
def panel(k):
    ax = fig.add_axes([xs[k] / W, y0 / H, ws[k] / W, h / H]); ax.set_ylim(LO, HI); ax.set_yticks([Y(v) for v in TK], [f'{v}' for v in TK] if k == 0 else [''] * len(TK)); ax.grid(axis='y', color=RULE, lw=.5); ax.set_axisbelow(True); letter(ax, 'abcde'[k], dx=-.45 if k == 0 else -.15); return ax
GP = {n: js('gaps', f'{n}_0') for n in R}
RL = {n: js('rivalloss', f'{n}_0') for n in R}
def at(n, p, q): return (FR[n]['ours'] if q == 'settled' else FR[n]['surprise']) if p == .05 else GP[n][f'loss {p} 6']['settled'] if p > .05 and q == 'settled' else R[n][f'loss {p}'][q]
# a losses
p = [0., .05, .1, .2, .3, .4]; x = 100 * np.array(p); ax = panel(0); O = np.array([[at(n, v, 'settled') for v in p] for n in R]); V = np.array([[at(n, v, 'event') for v in p] for n in R]); 
ax.plot(x, Y(O.mean(0)), color=BRICK, lw=2.1, marker='o', ms=4.2, mec='white', mew=.5, zorder=5, clip_on=False); ax.plot(x, Y(V.mean(0)), color=SLATE, lw=1.5, ls=DA, marker='s', ms=3.6, mfc='white', zorder=4); U = np.array([[RL[n][f'loss {v}']['settled'] for v in p] for n in R]); ax.plot(x, Y(U.mean(0)), color=SLATE, lw=1.6, marker='D', ms=3.6, mec='white', mew=.5, zorder=4, clip_on=False); print('event, our decoder', dict(zip(p, U.mean(0).round(2)))); bu = [np.mean([GP[n][f'burst {v} 6']['settled'] for n in R]) for v in (.1, .3)]; ax.scatter([10, 30], [Y(v) for v in bu], marker='*', s=54, color=OCHRE, ec=INK, lw=.5, zorder=7)
print('losses', dict(zip(p, O.mean(0).round(2))), 'event', dict(zip(p, V.mean(0).round(2))), 'bursts', np.round(bu, 2), 'lowest at 30 %', O[:, 4].min().round(1)); ax.set_xlabel('Frames lost (%)'); ax.set_ylabel('Accuracy (%)'); ax.set_xlim(-1.5, 41.5)
for s, c, y, m in (('FOUR COLORS', BRICK, .95, 'o'), ('same, losses in bursts', GOLD, .872, '*'), ('event-triggered address', '#3B658F', .795, 's'), ('same, our decoder', '#3B658F', .718, 'D')): ax.plot([.055], [y], marker=m, ms=3.8 if m != '*' else 6, color=c, mfc=OCHRE if m == '*' else c if m in 'oD' else 'white', mec=INK if m == '*' else c, mew=.5 if m == '*' else 1.0, transform=ax.transAxes, zorder=8); ax.text(.105, y, s, transform=ax.transAxes, fontsize=FS, color=c, va='center', bbox=dict(fc='white', ec='none', pad=.3), zorder=7)
def pairs(ax, a, b, la, lb):
    for j, n in enumerate(R):
        ax.plot([j, j], [Y(a[j]), Y(b[j])], color=shade(NC[n], .5), lw=1.6, zorder=2); ax.scatter(j, Y(a[j]), marker=NM[n], s=26 * MS[n] ** 2, color='white', ec=NC[n], lw=1.1, zorder=3); ax.scatter(j, Y(b[j]), marker=NM[n], s=30 * MS[n] ** 2, color=NC[n], ec='white', lw=.5, zorder=4)
    ax.set_xticks(range(len(R)), [dict(heat='Heat', museum='Mus.', work='Work', school='School', valley='Valley', snow='Snow', homes='Homes', traffic='Fwy.')[n] for n in R], rotation=90); ax.tick_params(axis='x', length=0); ax.set_xlim(-.6, len(R) - .4); ax.text(.03, .13, 'open: ' + la, transform=ax.transAxes, fontsize=FS, va='center'); ax.text(.03, .05, 'filled: ' + lb, transform=ax.transAxes, fontsize=FS, va='center')
ax = panel(1); pairs(ax, O[:, 1], O[:, 4], '5% lost', '30% lost')
ax = panel(2); mo = [R[n]['moved']['moved'] for n in R]; ot = [R[n]['moved']['others'] for n in R]; pairs(ax, ot, mo, 'others', 'moved'); print('moved', dict(zip(R, np.round(mo, 2))), 'others', dict(zip(R, np.round(ot, 2))))
# d installation
ax = panel(3)
for n in ORDER:
    q = [(js('install', f'{n}_{d}_0') or {}) for d in (7, 14, 60)]; q = sorted({(v['days'], v['final']) for v in q if v}); ax.plot([a for a, _ in q], [Y(b) for _, b in q], color=NC[n], lw=1.5, marker=NM[n], ms=4.4 * MS[n], mec='white', mew=.5, clip_on=False); print('installation', n, [(a, round(b, 2)) for a, b in q])
ax.set_xscale('log'); ax.set_xticks([7, 14, 28, 60], ['7', '14', '28', '60']); ax.minorticks_off(); ax.set_xlabel('Installation (days)'); ax.set_xlim(6.2, 68)
# e months
ax = panel(4); q = js('months', 'year_0')
if q: m = np.arange(1, len(q['rows']) + 1); ax.bar(m, [a[1] * (Y(84.) - LO) / .4 for a in q['rows']], bottom=LO, width=.72, fc=shade(NC['work'], .72), ec=shade(NC['work'], .2), lw=.5, zorder=1); ax.plot(m, [Y(a[0]) for a in q['rows']], color=BRICK, lw=1.8, marker='o', ms=4, mec='white', mew=.5, zorder=4); print('months', [(round(a, 2), round(b, 3)) for a, b in q['rows']]); ax.set_xlim(.4, len(m) + .62); ax.set_xticks(range(1, len(m) + 1, 3))
ax.plot([len(m) + .62] * 2, [LO, Y(84.)], color=INK, lw=.6, clip_on=False) if q else None
for v in (0, 20, 40): yy = LO + v / 40 * (Y(84.) - LO); ax.plot([len(m) + .62, len(m) + .82] if q else [0, 0], [yy] * 2, color=INK, lw=.7, clip_on=False); ax.text((len(m) if q else 0) + .92, yy, str(v), fontsize=FS, va='center')
ax.text(1.27, .26, 'Long frames (%)', transform=ax.transAxes, rotation=270, va='center', ha='center', fontsize=FM_); ax.set_xlabel('Month')
save(fig, 'fig8_robust')
