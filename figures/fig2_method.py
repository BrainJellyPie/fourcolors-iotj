"""Method overview, drawn by hand in inch coordinates.  Shapes are illustrative; no data, no results."""
from style import *
from scipy.spatial import Voronoi
from scipy.interpolate import make_interp_spline
rg = np.random.default_rng(11)
H = 2.80
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
T, S_ = 8.4, 7.7


def text(x, y, s, size=S_, c=INK, ha='left', va='center', w='normal', **k): return ax.text(x, y, s, fontsize=size, color=c, ha=ha, va=va, fontweight=w, **k)


def box(x, y, w, h, title, fc=PAPER, bar=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.05', fc=fc, ec=shade(bar, .55), lw=.6, zorder=2)); text(x + .06, y + h - .098, title, T, w='semibold', zorder=6, c=shade(bar, -.25))


def arrow(p, c=INK, lw=1.1, head_=.055, z=4, dash=None, ends=True):
    """Orthogonal path with rounded corners and a solid head."""
    p = [np.array(q, float) for q in p]; r = .05; v = [p[0]]; k = [Path.MOVETO]
    for a, b, d in zip(p[:-2], p[1:-1], p[2:]):
        u1 = (a - b) / np.linalg.norm(a - b); u2 = (d - b) / np.linalg.norm(d - b); v += [b + u1 * r, b, b + u2 * r]; k += [Path.LINETO, Path.CURVE3, Path.CURVE3]
    u = (p[-1] - p[-2]) / np.linalg.norm(p[-1] - p[-2]); v.append(p[-1] - u * head_ * (.8 if ends else 0)); k.append(Path.LINETO)
    ax.add_patch(PathPatch(Path(v, k), fc='none', ec=c, lw=lw, zorder=z, ls=dash or '-', capstyle='butt'))
    if ends:
        n = np.array([-u[1], u[0]]); q = p[-1]; ax.add_patch(Polygon([q, q - u * head_ + n * head_ * .5, q - u * head_ - n * head_ * .5], fc=c, ec='none', zorder=z + 1))


def smooth(y, n=80): x = np.arange(len(y)); xx = np.linspace(0, len(y) - 1, n); return xx / (len(y) - 1), make_interp_spline(x, y)(xx)


def ink(code, D):
    """First two bits choose the ink, later bits its shade."""
    if D == 1: return ['#C27A45', '#5D8791'][code]
    h = FOUR[code >> (D - 2)]
    if D == 2: return h
    if D == 3: return shade(h, [-.16, .42][code & 1])
    return shade(h, [-.22, .06, .34, .60][code & 3])


PENS = [ink(0, 4), GOLD, SAGE, SLATE, BRICK]                # sensors, bottom to top
# ------------------------------------------------------------------ bands
for y, h, c, s in ((1.553, 1.222, '#EDF1F5', 'Installation'), (.025, 1.222, '#F8F0E6', 'Operation')):
    ax.add_patch(FancyBboxPatch((.04, y), W - .08, h, boxstyle='round,pad=0,rounding_size=.07', fc=c, ec='none', zorder=0)); text(.14, y + h / 2, s, T, ha='center', w='semibold', rotation=90, c=NAVY if y > 1 else BRICK)
top, th, by, bh = 1.598, 1.135, .070, 1.135
XA = np.cumsum([.26, 1.12 + .14, 1.48 + .14, 1.16 + .14, 1.60 + .14]); WA = [1.12, 1.48, 1.16, 1.60, .91]
XB = np.cumsum([.26, 1.97 + .14, .92 + .14, 1.61 + .15, .97 + .14]); WB = [1.97, .92, 1.61, .97, .79]

# A1 readings with senders
x, w = XA[0], WA[0]; box(x, top, w, th, 'Known senders', bar=NAVY)
for j in range(5):
    xx, yy = smooth(np.cumsum(rg.normal(size=9)) * .35 + np.sin(np.arange(9) * .9 + j)); y0 = top + .205 + j * .158; c = PENS[j]
    ax.plot(x + .50 + xx * .55, y0 + (yy - yy.mean()) / np.ptp(yy) * .115, color=c, lw=1.2, zorder=4); ax.add_patch(FancyBboxPatch((x + .06, y0 - .052), .34, .104, boxstyle='round,pad=0,rounding_size=.02', fc='white', ec=c, lw=.8, zorder=4))
    for q in range(6): ax.add_patch(Rectangle((x + .082 + q * .051, y0 - .03), .034, .06, fc=c if (j * 7 + q * q) % 3 else shade(c, .7), ec='none', zorder=5))
text(x + .06, top + .065, 'full address', c=DIM); text(x + w - .06, top + .065, 'history', c=DIM, ha='right')

# A2 prediction model
x, w = XA[1], WA[1]; box(x, top, w, th, 'Prediction model', bar=NAVY)
lab = ['last reading', 'daily course', 'network mean', 'shared change']; ys = [top + .875 - i * .2 for i in range(4)]; X1, X2, X3 = x + .87, x + 1.015, x + 1.16
n1 = [(X1, y) for y in ys]; n2 = [(X2, top + .905 - i * .167) for i in range(5)]; n3 = [(X3, top + .83 - i * .235) for i in range(3)]
for a in n1:
    for b in n2: ax.plot([a[0], b[0]], [a[1], b[1]], color=SLATE, lw=.35, alpha=.75, zorder=3)
for a in n2:
    for b in n3: ax.plot([a[0], b[0]], [a[1], b[1]], color=SLATE, lw=.35, alpha=.75, zorder=3)
for L, c in ((n1, OCHRE), (n2, SLATE), (n3, BRICK)):
    for p in L: ax.add_patch(Circle(p, .03, fc=c, ec='white', lw=.5, zorder=5))
for s, y in zip(lab, ys): text(X1 - .055, y, s, S_, ha='right', c=INK, fontstretch='condensed')
g = np.linspace(-1, 1, 90)
for j, (m, s, a) in enumerate(((.1, .13, 1.), (-.25, .3, .55), (.45, .2, .5))):
    d = a * np.exp(-.5 * ((g - m) / s) ** 2); x0 = X3 + .055; ax.fill_betweenx(n3[j][1] + g * .1, x0, x0 + d * .2, color=shade(BRICK, .35), lw=0, zorder=4); ax.plot(x0 + d * .2, n3[j][1] + g * .1, color=BRICK, lw=.8, zorder=5)
text(x + w / 2, top + .065, 'likely next readings', ha='center', c=DIM)

# map geometry shared by the next panels
th_ = np.linspace(0, 2 * np.pi, 200); blob = np.stack([.5 + (.485 + .02 * np.sin(5 * th_ + 1) + .013 * np.sin(9 * th_)) * np.cos(th_) * (1 + .05 * np.abs(np.sin(2 * th_))), .5 + (.475 + .022 * np.sin(4 * th_) + .013 * np.sin(11 * th_ + 2)) * np.sin(th_) * (1 + .06 * np.abs(np.sin(2 * th_)))], 1); blob = np.clip(blob, .0, 1.)
from scipy.cluster.vq import kmeans2
U = rg.random((9000, 2)); U = U[Path(blob).contains_points(U)]; P = kmeans2(U, 26, seed=4, minit='++', iter=12)[0]
M = np.concatenate([P, P * [-1, 1], P * [1, -1], [2, 0] + P * [-1, 1], [0, 2] + P * [1, -1]]); V = Voronoi(M); cells = [V.vertices[V.regions[V.point_region[i]]] for i in range(26)]
adj = {tuple(sorted(p)) for p in V.ridge_points.tolist() if max(p) < 26}
A = np.zeros((26, 26))
for i, j in adj: A[i, j] = A[j, i] = 1
A = A + .35 * (A @ A > 0) * (1 - np.eye(26))


def split(idx):
    best = None
    for t in range(400):
        s = rg.permutation(len(idx)) % 2
        for _ in range(30):
            c = A[np.ix_(idx, idx)]; f = np.array([c[i][s == s[i]].sum() - c[i][s != s[i]].sum() for i in range(len(idx))]); k = f.argmax()
            if f[k] <= 0 or abs(np.sum(s ^ (np.arange(len(idx)) == k)) - len(idx) / 2) > 2: break
            s[k] ^= 1
        e = sum(A[np.ix_(idx[s == q], idx[s == q])].sum() for q in (0, 1)); best = (e, s.copy()) if best is None or e < best[0] else best
    return best[1]


code = np.zeros(26, int); codes = []
for d in range(4):
    new = code * 2
    for g_ in np.unique(code):
        idx = np.flatnonzero(code == g_)
        if len(idx) > 1: new[idx] += split(idx)
    code = new; codes.append(code.copy())


def draw_map(x, y, w, h, cols, lw=.7, z=3, ec='white'):
    clip = PathPatch(Path(np.c_[x + blob[:, 0] * w, y + blob[:, 1] * h]), fc='none', ec=INK, lw=.9, zorder=z + 2); ax.add_patch(clip)
    for c, q in zip(cells, cols): p = Polygon(np.c_[x + c[:, 0] * w, y + c[:, 1] * h], fc=q, ec=ec, lw=lw, zorder=z, joinstyle='round'); ax.add_patch(p); p.set_clip_path(clip)


# A3 confusion graph
x, w = XA[2], WA[2]; box(x, top, w, th, 'Confusion graph', bar=NAVY); mx, my, mw, mh = x + .07, top + .135, w - .14, .81
draw_map(mx, my, mw, mh, [shade(SLATE, .62 + .25 * v) for v in rg.random(26)])
for i, j in adj:
    a, b = P[i], P[j]; s = rg.random()
    ax.plot([mx + a[0] * mw, mx + b[0] * mw], [my + a[1] * mh, my + b[1] * mh], color=BRICK, lw=.4 + 1.7 * s ** 2, alpha=.35 + .6 * s, zorder=5)
for p in P: ax.add_patch(Circle((mx + p[0] * mw, my + p[1] * mh), .021, fc='white', ec=INK, lw=.7, zorder=6))
text(x + w / 2, top + .065, 'risk of confusion', ha='center', c=DIM)

# A4 nested coloring
x, w = XA[3], WA[3]; box(x, top, w, th, 'Nested coloring', bar=NAVY); mw, mh = .478, .42; gx = [x + .045 + i * .516 for i in range(3)]
for i, (gx_, s) in enumerate(zip(gx, ('color', 'shade', 'tint'))):
    draw_map(gx_, top + .155, mw, mh, [ink(c, i + 2) for c in codes[i + 1]], lw=.45)
    text(gx_ + mw / 2, top + .075, s, ha='center', c=DIM)
root = (x + w * .5, top + .925); lv1 = [(x + w * f, top + .83) for f in (.27, .73)]; lv2 = [(x + w * f, top + .70) for f in (.13, .38, .62, .87)]
for a in lv1: ax.plot([root[0], a[0]], [root[1], a[1]], color=INK, lw=.8, zorder=3)
for i, a in enumerate(lv2): ax.plot([lv1[i // 2][0], a[0]], [lv1[i // 2][1], a[1]], color=INK, lw=.8, zorder=3)
ax.add_patch(Circle(root, .034, fc='white', ec=INK, lw=.8, zorder=5))
for i, a in enumerate(lv1): ax.add_patch(Circle(a, .038, fc=ink(i, 1), ec='white', lw=.6, zorder=5))
for i, a in enumerate(lv2):
    ax.add_patch(Circle(a, .038, fc=FOUR[i], ec='white', lw=.6, zorder=5))
    for k in range(4): ax.add_patch(Rectangle((a[0] - .1 + k * .052, a[1] - .078), .044, .03, fc=ink(i * 4 + k, 4), ec='none', zorder=5))
for a, b, s in ((root, lv1[0], '0'), (root, lv1[1], '1')): text((a[0] + b[0]) / 2 + (-.04 if s == '0' else .04), (a[1] + b[1]) / 2 + .035, s, ha='center', c=DIM)

# A5 code table
x, w = XA[4], WA[4]; box(x, top, w, th, 'Code table', bar=NAVY); nr, nc = 9, 9; cw, ch = .066, .067
for pg in range(2, -1, -1):
    ox, oy = x + .075 + pg * .06, top + .150 + pg * .055; ax.add_patch(Rectangle((ox - .015, oy - .015), nc * cw + .03, nr * ch + .03, fc='white', ec=INK, lw=.6, zorder=3 + (2 - pg) * 2))
    C = rg.integers(0, 16, (nr, nc))
    for i in range(nr):
        for j in range(nc): ax.add_patch(Rectangle((ox + j * cw, oy + i * ch), cw * .9, ch * .88, fc=ink(C[i, j], 4), ec='none', zorder=4 + (2 - pg) * 2))
text(x + w / 2, top + .065, 'new in each slot', ha='center', c=DIM)

for i in range(4): arrow([(XA[i] + WA[i], top + .56), (XA[i + 1], top + .56)], NAVY, 1.4, .07)

# ------------------------------------------------------------------ operation
# B1 rule of the device
x, w = XB[0], WB[0]; box(x, by, w, bh, 'Device: tag or address', bar=BRICK)
xx, yy = smooth(np.array([.3, .42, .35, .45, .40, .47, .44]), 60); tx, ty = x + .08 + xx * .50, by + .535 + yy * .42; ax.plot(tx, ty, color=SLATE, lw=1.3, zorder=4)
j0, j1 = (tx[-1], ty[-1]), (tx[-1] + .17, ty[-1] + .185); ax.plot([j0[0], j1[0]], [j0[1], j0[1]], color=STONE, lw=.8, ls=(0, (2, 1.5)), zorder=4); ax.plot([j0[0], j1[0]], [j0[1], j1[1]], color=BRICK, lw=1.5, zorder=4)
ax.add_patch(Circle(j0, .026, fc='white', ec=SLATE, lw=1, zorder=5)); ax.add_patch(Circle(j1, .034, fc=BRICK, ec='white', lw=.7, zorder=5)); arrow([(j1[0] + .06, j0[1]), (j1[0] + .06, j1[1] + .01)], BRICK, .9, .045)
text(x + .06, by + .565, 'change', c=BRICK, w='medium'); text(x + .47, by + .565, 'of reading', c=DIM)
yv = np.sort(rg.normal(.5, .16, 24)); ax.plot([x + .10, x + .84], [by + .315] * 2, color=INK, lw=.7, zorder=3)
for v in yv: ax.plot([x + .10 + .74 * np.clip(v, .02, .98)] * 2, [by + .315, by + .415], color=SLATE, lw=.9, zorder=4)
ax.add_patch(Rectangle((x + .38, by + .30), .20, .135, fc=shade(OCHRE, .45), ec=OCHRE, lw=.8, zorder=3)); ax.plot([x + .48] * 2, [by + .315, by + .455], color=BRICK, lw=1.4, zorder=5)
text(x + .06, by + .195, 'density', c=GOLD, w='medium'); text(x + .51, by + .195, 'near the value', c=DIM); text(x + .06, by + .075, 'address', w='semibold'); text(x + .50, by + .075, 'if many look-alikes', c=INK)
sx, sy, sw, sh = x + 1.14, by + .3155, .72, .62; ax.plot([sx, sx], [sy + sh, sy], color=INK, lw=.8, zorder=4); ax.plot([sx, sx + sw], [sy, sy], color=INK, lw=.8, zorder=4)
for i in range(5):
    k_ = 4 if i < 3 else 7; hh_ = .068
    for k in range(k_): ax.add_patch(Rectangle((sx + i * sw / 5 + .012, sy + .012 + k * hh_), sw / 5 - .022, hh_ - .010, fc=ink([2, 6, 9, 12, 14][i], 4) if k < 4 else '#E9E4D8', ec=shade(ink([2, 6, 9, 12, 14][i], 4), -.3) if k < 4 else STONE, lw=.35, zorder=3))
ax.plot([sx + 3 * sw / 5] * 2, [sy, sy + sh], color=BRICK, lw=1.0, ls=(0, (3, 1.6)), zorder=5); text(sx + .05, sy + sh - .035, 'bits', c=DIM); text(sx + sw, sy - .065, 'look-alikes', c=DIM, ha='right')

# B2 received messages
x, w = XB[1], WB[1]; box(x, by, w, bh, 'Messages', bar=BRICK); ln = [4, 4, 7, 4, 4, 7, 4]
for i, l in enumerate(ln):
    y = by + .845 - i * .112; c0 = [6, 1, 9, 13, 3, 11, 14][i]; lost = i == 4; bx = x + .335
    for k in range(l): ax.add_patch(Rectangle((bx - .015 - (k + 1) * .040, y), .034, .085, fc=(ink(c0, 4) if k < 4 else '#E9E4D8') if not lost else shade(STONE, .7), ec=(shade(ink(c0, 4), -.35) if k < 4 else STONE) if not lost else shade(STONE, .3), lw=.4, zorder=4))
    ax.add_patch(Rectangle((bx, y), .30, .085, fc='white' if not lost else '#F4F1EA', ec=INK if not lost else STONE, lw=.7, ls='-' if not lost else (0, (2, 1.5)), zorder=4)); zz = np.linspace(0, 1, 30); ax.plot(bx + .04 + zz * .22, y + .042 + .022 * np.sin(zz * 9 + i * 1.3), color=SLATE if not lost else shade(STONE, .4), lw=.8, zorder=5)
    if lost: text(bx + .345, y + .042, 'lost', c=DIM)
    else:
        for r in (.03, .055): ax.add_patch(mpl.patches.Arc((bx + .335, y + .042), r * 2, r * 2, theta1=-50, theta2=50, ec=STONE, lw=.7, zorder=4))
text(x + .20, by + .075, 'tag', ha='center', c=DIM); text(x + .50, by + .075, 'reading', ha='center', c=DIM)

# B3 chains
x, w = XB[2], WB[2]; box(x, by, w, bh, 'One chain for each sensor', bar=BRICK); cx = [x + .16 + i * .32 for i in range(5)]; cy = [by + .87, by + .735, by + .60, by + .465]; pathA = [0, 1, 1, 0, 1]; pathB = [2, 2, 3, None, 2]
ax.add_patch(FancyBboxPatch((cx[1] - .11, by + .385), cx[4] - cx[1] + .22, .565, boxstyle='round,pad=0,rounding_size=.04', fc=shade(OCHRE, .84), ec=OCHRE, lw=.8, ls=(0, (3, 2)), zorder=2.5))
for t in range(4):
    for a in range(4):
        for b in range(4):
            if abs(a - b) <= 1 and not (t == 2 and b == 3) and not (t == 3 and a == 3): ax.plot([cx[t], cx[t + 1]], [cy[a], cy[b]], color=shade(STONE, .45), lw=.45, zorder=3)
for pth, c in ((pathA, BRICK), (pathB, NAVY)):
    q = [(cx[t], cy[p]) for t, p in enumerate(pth) if p is not None]; ax.plot([a for a, _ in q], [b for _, b in q], color=c, lw=2.0, zorder=4, alpha=.95)
for t in range(5):
    for a in range(4):
        if t == 3 and a == 3: ax.add_patch(Circle((cx[t], cy[a]), .037, fc='white', ec=STONE, lw=.7, ls=(0, (2, 1.2)), zorder=5)); continue
        on = [pathA[t] == a, pathB[t] == a]; ax.add_patch(Circle((cx[t], cy[a]), .044 if any(on) else .034, fc=BRICK if on[0] else NAVY if on[1] else 'white', ec='white' if any(on) else STONE, lw=.7, zorder=5))
arrow([(cx[1], by + .31), (cx[4] + .05, by + .31)], GOLD, .9, .045); arrow([(cx[4] + .05, by + .265), (cx[1], by + .265)], GOLD, .9, .045); text(cx[0] - .1, by + .288, 'smooth', c=GOLD, w='medium')
text(x + .06, by + .180, 'candidates share the tag;', c=DIM); text(x + .06, by + .075, 'gaps bridge lost reports', c=DIM)

# B4 one sender for each message
x, w = XB[3], WB[3]; box(x, by, w, bh, 'One sender', bar=BRICK); lx, rx = x + .22, x + .73; ly = [by + .865 - i * .143 for i in range(5)]; ry = list(ly)
E_ = [(0, 0, 1), (0, 1, .3), (1, 1, 1), (1, 0, .35), (1, 2, .25), (2, 3, 1), (2, 2, .3), (3, 2, 1), (3, 3, .3), (3, 4, .2), (4, 4, 1), (4, 3, .25)]
for i, j, s in E_: ax.plot([lx, rx], [ly[i], ry[j]], color=BRICK if s == 1 else STONE, lw=1.5 if s == 1 else .55, alpha=1 if s == 1 else .7, zorder=3 + (s == 1))
for i in range(5): ax.add_patch(Circle((lx, ly[i]), .043, fc=PENS[::-1][i], ec='white', lw=.6, zorder=5)); ax.add_patch(Rectangle((rx - .042, ry[i] - .036), .084, .072, fc='white', ec=INK, lw=.7, zorder=5)); ax.plot(rx + np.linspace(-.026, .026, 12), ry[i] + .014 * np.sin(np.linspace(0, 6, 12) + i), color=SLATE, lw=.7, zorder=6)
text(x + .05, by + .175, 'sensors', c=DIM); text(x + w - .05, by + .175, 'reports', ha='right', c=DIM); text(x + w / 2, by + .075, 'one report each', ha='center', c=DIM)

# B5 resulting series
x, w = XB[4], WB[4]; box(x, by, w, bh, 'Data', bar=BRICK)
for j in range(5):
    y0 = by + .24 + j * .155; c = PENS[j]; q = np.cumsum(rg.normal(size=8)) * .4 + np.sin(np.arange(8) + j); xx, yy = smooth(q, 60); ax.add_patch(Circle((x + .105, y0), .04, fc=c, ec='white', lw=.6, zorder=5)); ax.plot(x + .20 + xx * .51, y0 + (yy - yy.mean()) / np.ptp(yy) * .115, color=c, lw=1.3, zorder=4)
text(x + w / 2, by + .075, 'sender known', ha='center', c=DIM)

mid = by + .54
for i in (0, 1, 3): arrow([(XB[i] + WB[i], mid), (XB[i + 1], mid)], BRICK, 1.4, .07)
arrow([(XB[2] + WB[2], mid + .1), (XB[3], mid + .1)], BRICK, 1.4, .07); arrow([(XB[3], mid - .1), (XB[2] + WB[2], mid - .1)], BRICK, 1.4, .07)
# links between the bands
y1, y2, y3 = 1.494, 1.400, 1.306; bt = by + bh


def tagtext(x, y, s, c, h=.06):
    t = text(x, y, s, S_, c, ha='center', w='medium', zorder=8); b = t.get_window_extent(fig.canvas.get_renderer()); w = b.width / fig.dpi + .05
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc='white', ec='none', zorder=7))



arrow([(XA[0] + .45, top), (XA[0] + .45, bt)], NAVY, 1.2, .065)
arrow([(XA[4] + .5, top), (XA[4] + .5, y2), (XB[0] + 1.35, y2), (XB[0] + 1.35, bt)], GOLD, 1.2, .065); arrow([(XB[3] + .3, y2), (XB[3] + .3, bt)], GOLD, 1.2, .065)
arrow([(XA[1] + .75, top), (XA[1] + .75, y1), (XB[2] + 1.0, y1), (XB[2] + 1.0, bt)], SLATE, 1.2, .065)
arrow([(XB[4] + .4, bt), (XB[4] + .4, y3), (XB[2] + 1.35, y3), (XB[2] + 1.35, bt)], BRICK, 1.2, .065)
arrow([(XB[1] + .2, bt), (XB[1] + .2, y3), (XB[2] + .45, y3), (XB[2] + .45, bt)], SAGE, 1.2, .065)
tagtext(XA[0] + .45, y2, 'daily course', NAVY, .135); tagtext(XB[0] + 1.75, y2, 'own codes', GOLD); tagtext(XB[3] - .22, y2, 'all codes', GOLD); tagtext(XA[1] + 1.55, y1, 'probabilities', SLATE); tagtext(XB[3] + .85, y3, 'shared change', BRICK); tagtext(XB[1] + .74, y3, 'network mean', SAGE)
save(fig, 'fig2_method')
