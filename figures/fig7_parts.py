"""What each part does, one long frame in four."""
from load import *
H = 2.72; fig = plt.figure(figsize=(W, H)); DARK = '#7C2318'
# a: assignments of the freeway detectors
Z = np.load(f'{RES}/two_traffic.npz'); A = np.load(f'{RES}/factorial/traffic_0.npz'); X = Z['X'][int(Z['T0']):int(Z['T0']) + len(A['lost'])]; lost = A['lost']
def okay(got):
    ok = np.zeros(got.shape); h, i = np.nonzero(got >= 0); m = got[h, i]; ok[h, m] = np.abs(X[h, i] - X[h, m]) < .05; ok[lost] = np.nan; return ok
K = [('random_turn', 'periodic address'), ('random_step', 'event-triggered'), ('colored_rule', 'FOUR COLORS')]; w = 1.27; hh = .80; T_ = 384; ya = H - .19 - hh; E = {k: okay(A[k].astype(int)) for k, _ in K}; st0 = len(lost) - T_
for k, (q, s) in enumerate(K):
    ok = E[q][st0:st0 + T_]; ax = fig.add_axes([(.40 + k * (w + .06)) / W, ya / H, w / W, hh / H]); im = np.ones(ok.T.shape + (3,)) * np.array(mc.to_rgb('#DFE8ED')); im[ok.T == 0] = mc.to_rgb(BRICK); im[np.isnan(ok.T)] = 1.
    ax.imshow(im, aspect='auto', extent=[0, 4, 0, ok.shape[1]], interpolation='nearest', rasterized=True); [v.set_visible(True) for v in ax.spines.values()]
    ax.set_xticks([0, 1, 2, 3, 4] if k == 2 else [0, 1, 2, 3]); ax.set_yticks([0, 64, 128], ['1', '64', '128'] if k == 0 else []); ax.text(0, 1.03, s, transform=ax.transAxes, fontsize=FS, va='bottom', ha='left'); ax.text(1, 1.03, f'{100 * np.nanmean(E[q]):.1f}%', transform=ax.transAxes, fontsize=FS, va='bottom', ha='right'); print(q, 100 * np.nanmean(E[q]))
    if k == 0: ax.set_ylabel('Detector'); letter(ax, 'a', dx=-.38, dy=1.0); fig.text(.31 / W, (ya - .045) / H, 'Day', fontsize=FS, ha='right', va='top')
# b: codes x choice of the long frames
y0 = .33; h2 = 1.06; wb = 1.62; ax = fig.add_axes([.40 / W, y0 / H, wb / W, h2 / H]); C = [('turn', 'regular\nintervals'), ('step', 'change\nonly'), ('rule', 'rule of the\ndevice')]
for i, (c, col, off) in enumerate((('random', SLATE, -.19), ('colored', BRICK, .19))):
    v = [100 - fact(c, q).mean() for q, _ in C]; ax.bar(np.arange(3) + off, v, width=.35, color=shade(col, .45), ec=col, lw=.8, hatch='////' if c == 'random' else None, zorder=2); [ax.text(k + off, a + .15, f'{a:.1f}', ha='center', va='bottom', fontsize=FS, color=DARK if c == 'colored' else INK) for k, a in enumerate(v)]; ax.add_patch(Rectangle((1.03, 7.75 - i * 1.15), .17, .72, fc=shade(col, .45), ec=col, lw=.8, hatch='////' if c == 'random' else None)); ax.text(1.27, 8.08 - i * 1.15, f'{c} codes', fontsize=FS, va='center')
ax.set_xticks(range(3), [s for _, s in C], fontsize=FS, linespacing=.95); ax.set_ylim(0, 9.2); ax.set_xlim(-.5, 2.5); ax.set_yticks([0, 4, 8]); ax.set_ylabel('Errors (%)', labelpad=2); ax.tick_params(axis='x', length=0); letter(ax, 'b', dx=-.38, dy=1.0)
# c: how long a wrong assignment lasts
P = [js('parts2', f'{n}_0') for n in ORDER]; P = [p for p in P if p]; xc = .40 + wb + .50; wc = .40 + 3 * w + .12 - xc; ax = fig.add_axes([xc / W, y0 / H, wc / W, h2 / H])
if P:
    for q, c, ls, s in (('streak short one', STONE, (0, (3, 1.6)), 'same codes all day'), ('streak short', BRICK, '-', 'new table in each slot')): v = np.mean([p[q] for p in P], 0); ax.plot(np.arange(1, 101), np.where(v[:100] > 0, v[:100], np.nan), color=c, lw=1.8 if c == BRICK else 1.5, ls=ls); print(q, 'all', v[0].round(2), 'series of 12 or more', v[11].round(2))
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xticks([1, 3, 10, 30, 100], ['1', '3', '10', '30', '100']); ax.set_yticks([.1, 1, 10], ['0.1', '1', '10']); ax.minorticks_off(); ax.set_ylim(.05, 45); ax.set_xlim(1, 100); ax.set_xlabel('Wrong assignments in a row'); ax.set_ylabel('Messages (%)', labelpad=1); letter(ax, 'c', dx=-.38, dy=1.0); ax.text(95, 30, 'same codes all day', fontsize=FS, color=DIM, ha='right', va='center'); ax.text(1.15, .135, 'new table in\neach slot', fontsize=FS, color=BRICK, va='center', linespacing=.95)
# d: parts
if P:
    NN = [n for n in ORDER if js('parts2', f'{n}_0')]; nm = [('no size evidence', 'frame size as evidence'), ('no exclusion', 'one sender per message'), ('one table', 'new table in each slot'), ('one range', 'codes by reading range')]; G = {k: np.array([p['full'] - p[k] for p in P]) for k, _ in nm}
    F = np.array([[fact('colored', 'rule')[ORDER.index(n), 0] - fact(c, q)[ORDER.index(n), 0] for n in NN] for c, q in (('random', 'rule'), ('colored', 'step'), ('colored', 'turn'))]); G.update({'rc': F[0], 'dens': F[1], 'turn': F[2]}); nm += [('rc', 'colored codes'), ('dens', 'density and offset'), ('turn', 'rule of the device')]
    od = sorted(nm, key=lambda q: -G[q[0]].mean()); print('parts', {b: (G[a].mean().round(2), G[a].min().round(2), G[a].max().round(2)) for a, b in od}); x4 = .40 + 3 * w + .12 + 1.60; w4 = W - x4 - .07; h4 = H - .13 - .33; ax = fig.add_axes([x4 / W, y0 / H, w4 / W, h4 / H]); sy = lambda v: np.sign(v) * np.log1p(np.abs(v) / .5)
    for i, (k, s) in enumerate(od):
        if i % 2 == 0: ax.axhspan(i - .5, i + .5, color='#F3F5F5', lw=0, zorder=0)
        ax.plot([0, sy(G[k].mean())], [i, i], color=shade(BRICK, .66), lw=9, solid_capstyle='butt', zorder=2); q = sorted(zip(G[k], NN)); px = [sy(v) for v, _ in q]; dy = np.zeros(len(q)); near = .060 / w4 * 6.5; cut = [0] + [a for a in range(1, len(q)) if px[a] - px[a - 1] >= near] + [len(q)]
        for a, b in zip(cut[:-1], cut[1:]): dy[a:b] = {1: [0], 2: [.15, -.15], 3: [.23, -.23, 0]}.get(b - a, ([.30, -.30, .10, -.10] * 3)[:b - a])
        for (v, n), p_, d_ in zip(q, px, dy): ax.scatter(p_, i + d_, s=14 * MS[n] ** 2, marker=NM[n], color=NC[n], ec='white', lw=.3, zorder=3, clip_on=False)
    ax.axvline(0, color=INK, lw=.7); ax.set_yticks(range(len(od)), [s for _, s in od]); ax.set_ylim(len(od) - .5, -.5); tk = [-1, 0, 1, 3, 10, 30]; ax.set_xticks([sy(v) for v in tk], [f'{v}'.replace('-', '−') for v in tk]); ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False); ax.set_xlabel('Accuracy lost (points)'); fig.text((x4 - 1.55) / W, (H - .13 + .015) / H, 'd', fontsize=FL, fontweight='bold', va='bottom')
save(fig, 'fig7_parts')
