"""Why a reading reveals its sender, and which messages need the address."""
from load import *
Z = np.load(f'{RES}/two_hospital.npz', allow_pickle=True); X = Z['X']; T0, P, D = int(Z['T0']), int(Z['P']), int(Z['D']); tab = Z['tab']; L_ = Z['length']; N = X.shape[1]
H = 2.62; fig = plt.figure(figsize=(W, H))


def ink4(c, D):
    c = np.asarray(c) >> (D - 4); return np.array([shade(FOUR[q >> 2], [-.10, .18, .42, .64][q & 3]) for q in c])


# a: the map: every point of the time-value plane belongs to the room that is closest to it
h0, nh = 60, 73; res = 12; t = np.arange(0, nh - 1, 1 / res); xs = np.stack([np.interp(t, np.arange(nh), X[T0 + h0:T0 + h0 + nh, i]) for i in range(N)], 1)
lo, hi = np.quantile(xs, [.0, 1.]); lo, hi = np.floor(lo * 2) / 2 + .5, np.ceil(hi * 2) / 2 - .3; ny = 620; yy = np.linspace(lo, hi, ny); own = np.abs(yy[:, None, None] - xs[None]).argmin(2)
from scipy.ndimage import median_filter
C = ink4(tab[0, :, 0], D)[own]; edge = np.zeros(own.shape, bool); edge[1:] |= own[1:] != own[:-1]; edge[:, 1:] |= own[:, 1:] != own[:, :-1]
C = C * .84 + .16; C[edge] = np.array(mc.to_rgb('#FFFDF7'))
ax = fig.add_axes([.37 / W, .33 / H, 3.04 / W, (H - .52) / H]); ax.imshow(C, extent=[0, nh - 1, lo, hi], origin='lower', aspect='auto', interpolation='lanczos', rasterized=True); [s.set_visible(True) for s in ax.spines.values()]
j = int(np.argsort(np.abs(np.median(xs, 0) - np.median(xs)))[3]); ax.plot(t, xs[:, j], color='white', lw=3.0); ax.plot(t, xs[:, j], color=INK, lw=1.5)
ax.set_xticks([0, 24, 48, 72]); ax.set_xlabel('Hour'); ax.set_ylabel('Room temperature (°C)'); ax.set_ylim(lo, hi); head(ax, 'Readings of sixty hospital rooms'); letter(ax, 'a', dx=-.35, dy=1.0); ax.annotate('one room', (t[int(10 * res)], xs[int(10 * res), j]), xytext=(6.5, lo + .95), fontsize=FS, ha='left', va='center', bbox=dict(fc='white', ec='none', pad=1.0), arrowprops=dict(arrowstyle='-', color=INK, lw=.8, shrinkA=0, shrinkB=1))

# b: the rule: which messages carry the address
x1 = .37 + 3.04 + .42; ax = fig.add_axes([x1 / W, (H - .19 - .92) / H, 1.34 / W, .92 / H]); a = float(Z['a']); r = np.linspace(0, 6, 240); den = np.logspace(-1, 1.8, 240); cut = 2 ** (4 - a - 1.5 * np.log2(1 + r ** 2))
ax.fill_between(r, cut, 80, color=shade(SLATE, .52), lw=0); ax.fill_between(r, .05, cut, color='#FBF6EA', lw=0); ax.plot(r, cut, color=NAVY, lw=1.5)
ax.set_yscale('log'); ax.set_ylim(.1, 60); ax.set_xlim(0, 6); ax.set_yticks([.1, 1, 10], ['0.1', '1', '10']); ax.minorticks_off(); ax.set_xticks([0, 2, 4, 6]); ax.set_xlabel('Relative deviation'); ax.set_ylabel('Look-alikes', labelpad=0)
ax.text(5.8, 14, 'full address', ha='right', va='center', fontsize=FS); ax.text(.18, .26, 'tag', ha='left', va='center', fontsize=FS)
head(ax, 'When to add bits'); letter(ax, 'b', dx=-.36, dy=1.0)

# c: one room, two days: the address is sent at the unusual changes
ax = fig.add_axes([x1 / W, .33 / H, 1.34 / W, .77 / H]); LO_ = L_ > 4; Y_ = X[T0:T0 + len(L_)]
def quality(h, i): q = LO_[h:h + 48, i]; st_ = np.abs(np.diff(X[T0 + h - 1:T0 + h + 48, i])); return (st_[q].mean() - st_[~q].mean()) * np.ptp(Y_[h:h + 48, i]) if 6 <= q.sum() <= 14 else -9
h1, i1 = max(((h, i) for i in range(N) for h in range(24, len(L_) - 48, 24)), key=lambda q: quality(*q)); tr = Y_[h1:h1 + 48, i1]; q = LO_[h1:h1 + 48, i1]; print('example room', i1, 'from hour', h1, 'with address', int(q.sum()), 'of 48')
ax.plot(np.arange(48), tr, color=BRICK, lw=1.4, zorder=2); ax.vlines(np.flatnonzero(q), tr.min() - np.ptp(tr) * .42, tr[q], color=shade(SLATE, .35), lw=.8, zorder=1); ax.scatter(np.flatnonzero(q), tr[q], s=15, color=NAVY, ec='white', lw=.5, zorder=4)
ax.set_xlim(-1, 48.6); ax.set_ylim(tr.min() - np.ptp(tr) * .42, tr.max() + np.ptp(tr) * .12); ax.set_xticks([0, 24, 48]); ax.set_xlabel('Hour'); ax.set_yticks([np.ceil(tr.min()), np.floor(tr.max())], [f'{np.ceil(tr.min()):.0f}', f'{np.floor(tr.max()):.0f}']); ax.set_ylabel('°C', labelpad=2); letter(ax, 'c', dx=-.36, dy=1.0)
k = np.flatnonzero(~q); ax.text(.985, .06, 'dots: full address', transform=ax.transAxes, ha='right', va='bottom', fontsize=FS, color=NAVY, bbox=dict(fc='white', ec='none', pad=.6), zorder=6)

# d: look-alikes per message on every network
x2 = x1 + 1.34 + .83; ax = fig.add_axes([x2 / W, .33 / H, (W - x2 - .05) / W, (H - .52) / H]); g = np.linspace(-9, 7, 400)
for k, n in enumerate(ORDER):
    v = np.log2(np.load(f'{RES}/law_{n}_0.npz')['rivals'].ravel() + 2 ** -8.5); d = np.histogram(v, bins=np.linspace(-9, 7, 65))[0].astype(float); d = np.convolve(d, [.1, .2, .4, .2, .1], 'same'); d /= d.max(); c = np.linspace(-9, 7, 65); c = (c[1:] + c[:-1]) / 2; y0 = 7 - k
    ax.fill_between(c, y0, y0 + d * 1.25, color=shade(NC[n], .25), lw=0, zorder=10 + k, alpha=.95); ax.plot(c, y0 + d * 1.25, color=NC[n], lw=1.0, zorder=10 + k); ax.plot([-9, 7], [y0, y0], color=NC[n], lw=.6, zorder=10 + k)
    q = np.median(v); ax.plot([q, q], [y0 + .02, y0 + .5], color=INK, lw=1.4, zorder=20)
ax.set_yticks(np.arange(8) + .3, [NAMES[n].replace('Museum stores', 'Museums').replace('Alpine valley', 'Valley').replace('Snow basin', 'Snow') for n in ORDER[::-1]]); ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False); ax.set_xlim(-9, 7); ax.set_ylim(-.05, 8.35); ax.set_xticks([-8, -4, 0, 4], ['2$^{-8}$', '2$^{-4}$', '1', '2$^{4}$']); ax.set_xlabel('Look-alikes per message', x=.36); letter(ax, 'd', dx=-.76, dy=1.0); head(ax, 'Look-alikes by network', x=-.42)
ax.plot([-3.3] * 2, [7.93, 8.29], color=INK, lw=1.4); ax.text(-2.6, 8.11, 'median', fontsize=FS, va='center')
save(fig, 'fig1_why')
