"""Frames of 2 and 3 bytes: all methods at the same average size."""
from load import *
Q = [0., .125, .25, .5]; F4 = four_bits(); DARK = '#7C2318'; COLR = {n: equal('colored', 4)[i] for i, n in enumerate(ORDER)}
RV = np.stack([np.array([[js('rival', f'{n}_{k}')[str(q)] for k in (0, 1, 2)] for n in ORDER]) if q != .25 else fact('random', 'step') for q in (.125, .25, .5)])
R = {'FOUR COLORS': [frames_('ours', q) for q in Q], 'FOUR COLORS, immediate': [frames_('ours_now', q) for q in Q], 'Event-triggered, our decoder': [None] + list(RV), 'Event-triggered address': [frames_('surprise', q) for q in Q], 'Periodic address': [None] + [frames_('periodic', q) for q in Q[1:]]}
up = [(k, R[k][2].mean(1), k.startswith('FOUR')) for k in R]
dn = [('FOUR COLORS', frames_('ours', 0.).mean(1), True), ('Random codes, our decoder', np.array([np.mean(v) for v in equal('random', 4)]), False), ('Random codes, our model', F4['neural'].mean(1), False), ('Random codes, SuperGlue', F4['superglue'].mean(1), False), ('Random codes, JPDA', F4['jpda'].mean(1), False), ('Correlation reuse', F4['spatial'].mean(1), False)]
for k, a, _ in up + dn: print(f'{k:36s}', a.round(2), a.mean().round(2))
H = 2.72; fig = plt.figure(figsize=(W, H)); x0, w0 = 1.68, 3.02; rh = .172; nc = 8
def block(y0, rows, lab):
    nr = len(rows); ax = fig.add_axes([x0 / W, y0 / H, w0 / W, nr * rh / H])
    for i, (nm, a, own) in enumerate(rows):
        for j in range(nc + 1):
            v = a.mean() if j == nc else a[j]; xx = j + (.12 if j == nc else 0); ax.add_patch(Rectangle((xx + .02, i + .04), .96, .92, fc=BLUSH(np.clip((v - 45) / 55, 0, 1)) if own else LIGHT(np.clip((v - 40) / 60, 0, 1)), ec='none')); ax.text(xx + .5, i + .53, f'{v:.1f}', ha='center', va='center', fontsize=FS, color=DARK if own else INK)
    ax.set_xlim(0, nc + 1.12); ax.set_ylim(nr, 0); ax.set_yticks(np.arange(nr) + .5, [r[0] for r in rows]); ax.tick_params(length=0); ax.set_xticks([]); [s.set_visible(False) for s in ax.spines.values()]
    [q.set_color(DARK) for q, r in zip(ax.get_yticklabels(), rows) if r[2]]; fig.text((x0 - .045) / W, (y0 + nr * rh + .045) / H, lab, fontsize=FS, fontweight='semibold', va='bottom', ha='right', color=NAVY, linespacing=1.05); return ax
yb = .03; block(yb, dn, 'Short frames only, 2 bytes'); yt = yb + len(dn) * rh + .21; ax = block(yt, up, 'One long frame in four,\n2.25 bytes on average')
for j, n in enumerate(ORDER):
    ax.plot([j + .06, j + .94], [-.40] * 2, color=NC[n], lw=1.3, clip_on=False, zorder=2, solid_capstyle='butt'); ax.scatter(j + .5, -.40, marker=NM[n], s=24 * MS[n] ** 2, color=NC[n], ec='white', lw=.7, clip_on=False, zorder=3)
    for k, s in enumerate(SHORT[n].split('\n')): ax.text(j + .5, -1.80 + .78 * k, s, ha='center', va='baseline', fontsize=7.2)
ax.text(nc + .62, -1.02, 'Mean', ha='center', va='baseline', fontsize=FS); fig.text(.01 / W, (H - .02) / H, 'a', fontsize=FL, fontweight='bold', va='top'); None
# b: errors against the average frame
x1 = x0 + w0 + .46; w1 = W - x1 - .06; hb = .84; ax = fig.add_axes([x1 / W, (H - .19 - hb) / H, w1 / W, hb / H]); xs = [2 + q for q in Q]
for k, c, ls, m in (('Periodic address', STONE, (0, (1.5, 1.3)), '^'), ('Event-triggered address', SLATE, (0, (4, 1.5)), 's'), ('Event-triggered, our decoder', NAVY, '-', 'D'), ('FOUR COLORS', BRICK, '-', 'o')):
    y = [np.nan if v is None else 100 - v.mean() for v in R[k]]; ax.plot(xs, y, color=c, lw=2.0 if c == BRICK else 1.4, ls=ls, marker=m, ms=4.2, mfc=c if c in (BRICK, NAVY) else 'white', mec='white' if c in (BRICK, NAVY) else c, mew=.5 if c in (BRICK, NAVY) else .9)
ax.set_yscale('log'); ax.set_yticks([1, 3, 10, 30], ['1', '3', '10', '30']); ax.minorticks_off(); ax.set_ylim(.45, 34); ax.set_xticks([2, 2.125, 2.25, 2.375, 2.5], ['2', '', '2.25', '', '2.5']); ax.set_xlabel('Average bytes per frame'); ax.set_ylabel('Errors (%)', labelpad=1); ax.grid(axis='y', color=RULE, lw=.5); ax.set_axisbelow(True); head(ax, 'Mean over networks'); letter(ax, 'b', dx=-.42, dy=1.0)
ax.text(2.25, .70, 'FOUR COLORS', color=DARK, fontsize=FS, ha='right', va='center')
# c: random against colored codes, everything else equal
hc = H - .19 - hb - .34 - .19 - .20; ax = fig.add_axes([x1 / W, .20 / H, w1 / W, hc / H]); c_, r_ = 100 - fact('colored', 'rule').mean(1), 100 - fact('random', 'rule').mean(1); q = r_ / c_; print('errors random / colored with one long frame in four', dict(zip(ORDER, q.round(2))), 'colored', c_.round(3), 'random', r_.round(3))
for j, n in enumerate(ORDER):
    if c_[j] < .01: ax.text(j, 1.12, 'n/a', ha='center', va='bottom', fontsize=FS, color=DIM); continue
    ax.bar(j, q[j], width=.74, color=shade(NC[n], .25), ec=NC[n], lw=.6, zorder=2); ax.text(j, q[j] + .12, f'{q[j]:.1f}', ha='center', va='bottom', fontsize=FS)
[ax.scatter(j, -.62, marker=NM[n], s=20 * MS[n] ** 2, color=NC[n], lw=0, clip_on=False) for j, n in enumerate(ORDER)]
ax.axhline(1, color=INK, lw=.8, ls=(0, (3, 2)), zorder=3); ax.set_xticks([]); ax.set_xlim(-.55, 7.55); ax.set_ylim(0, 7.4); ax.set_yticks([0, 1, 3, 5, 7], ['0', '1', '3', '5', '7']); ax.set_ylabel('Error ratio', labelpad=1); head(ax, 'Random / colored codes'); letter(ax, 'c', dx=-.42, dy=1.0)
save(fig, 'fig4_frames')
