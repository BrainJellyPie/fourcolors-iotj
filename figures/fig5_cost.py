"""What the identity of the sender costs, for each number of bits that the payload leaves free."""
from style import *
H = 2.26; fig = plt.figure(figsize=(W, H)); y0 = .33; DARK = '#7C2318'
# The comparison uses one criterion: 99 % of the messages are assigned to their true sender. O is simulated, T2 is the limit of unique addresses for the same share.
SS = json.load(open(f'{RES}/strict_summary.json')); assert SS['nets'] == list(ORDER) and SS['below'] and not SS['bracket_failures']; O = np.array(SS['mean']); T2 = np.array(SS['limit99']); DD = SS['D']; T1 = np.array([[1. if b < DD[n] else 0. for b in range(8)] for n in ORDER]); print('true sender', np.round(O.mean(0), 3), 'limit', np.round(T2.mean(0), 3), O.mean(), T2.mean())
# a: mean over the networks
x0, w0 = .42, 1.80; h = H - y0 - .19; ax = fig.add_axes([x0 / W, y0 / H, w0 / W, h / H]); x = np.arange(8)
for v, c, ls, m, f in ((T1, STONE, (0, (1.5, 1.3)), '*', STONE), (T2, SLATE, (0, (4, 1.5)), 's', 'white'), (O, BRICK, '-', 'o', BRICK)): ax.plot(x, v.mean(0), color=c, lw=2.1 if c == BRICK else 1.5, ls=ls, marker=m, ms=4.4 if m != '*' else 6, mfc=f, mec=c if f == 'white' else 'white', mew=.9 if f == 'white' else .4, zorder=5 if c == BRICK else 3, clip_on=False)
ax.fill_between(x, O.mean(0), T2.mean(0), color=shade(BRICK, .88), lw=0, zorder=1); ax.set_xlim(-.15, 7.15); ax.set_ylim(0, 1.08); ax.set_yticks([0, .5, 1], ['0', '0.5', '1']); ax.set_xticks(x); ax.set_xlabel('Free bits in the last byte'); ax.set_ylabel('Bytes for 99% true senders', labelpad=1); ax.grid(axis='y', color=RULE, lw=.5); ax.set_axisbelow(True); letter(ax, 'a', dx=-.40, dy=1.0); head(ax, 'Mean over networks')
ax.text(2.0, .30, 'FOUR\nCOLORS', color=DARK, fontsize=FS, ha='right', va='center', linespacing=.95)
# b: every network
x1 = x0 + w0 + .92; w1 = 2.24; ax = fig.add_axes([x1 / W, y0 / H, w1 / W, h / H])
for i, n in enumerate(ORDER):
    for j in range(8):
        v = O[i, j]; fit = j >= DD[n]; ax.add_patch(Rectangle((j + .03, i + .05), .94, .90, fc='#F1F1ED' if fit else BLUSH(min(1, v)) if v > 0 else '#E3EEE6', ec='none')); ax.text(j + .5, i + .53, '–' if fit else f'{v:.2f}' if 0 < v < .995 else '0' if v == 0 else '1', ha='center', va='center', fontsize=FS, color=DIM if fit else INK)
ax.set_xlim(0, 8); ax.set_ylim(8, 0); ax.set_yticks(np.arange(8) + .5, [NAMES[n].replace('Museum stores', 'Museums').replace('Alpine valley', 'Valley').replace('Snow basin', 'Snow') for n in ORDER]); ax.set_xticks(np.arange(8) + .5, range(8)); ax.tick_params(length=0); [q.set_visible(False) for q in ax.spines.values()]; ax.set_xlabel('Free bits in the last byte'); head(ax, 'Bytes for 99% true senders'); letter(ax, 'b', dx=-.86, dy=1.0)
# c: share of the frame saved
x2 = x1 + w1 + .48; w2 = W - x2 - .13; ax = fig.add_axes([x2 / W, y0 / H, w2 / W, h / H]); o = np.linspace(8, 128, 200); f = lambda ref, o: 100 * (ref - 18) / (o + ref)
for ref, c, ls in ((48, BRICK, '-'), (24, NAVY, (0, (4.5, 1.4)))): ax.plot(o, f(ref, o), color=c, lw=1.9, ls=ls); ax.scatter(24, f(ref, 24), s=20, color=c, ec='white', lw=.5, zorder=5)
ax.plot([24, 24], [0, 51], color=INK, lw=.7, ls=(0, (1, 1.5)), zorder=3); ax.text(27, 49, 'EnOcean', fontsize=FS, va='center'); print('saved (%) in EnOcean', round(f(48, 24), 1), round(f(24, 24), 1)); ax.set_xlim(8, 128); ax.set_ylim(0, 58); ax.set_yticks([0, 20, 40]); ax.set_xticks([8, 64, 128]); ax.set_xlabel('Other bits in the frame'); ax.set_ylabel('Frame saved (%)', labelpad=1); letter(ax, 'c', dx=-.40, dy=1.0); ax.text(126, 38, '32-bit address', fontsize=FS, color=DARK, ha='right', va='center'); ax.text(126, 11.2, 'short address', fontsize=FS, color=NAVY, ha='right', va='center')
save(fig, 'fig5_cost')
