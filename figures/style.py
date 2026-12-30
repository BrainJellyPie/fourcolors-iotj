"""Shared look of the figures, IEEE two-column width.  The font Inter is used if its TrueType files are in figures/fonts, and a default font otherwise."""
import os, json, glob, numpy as np, matplotlib as mpl; mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm, colors as mc, patheffects as pe
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, Circle, PathPatch, FancyArrowPatch, Wedge
from matplotlib.path import Path
from matplotlib.collections import LineCollection, PolyCollection, PatchCollection
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.environ.get('FC_RES') or os.path.join(HERE, '..', 'results'); OUT = os.environ.get('FC_FIG') or os.path.join(RES, 'figures')
fm.fontManager.ttflist = [q for q in fm.fontManager.ttflist if not (q.name == 'Inter' and q.fname.endswith('.otf'))]      # only TrueType files are embedded correctly
for f in glob.glob(HERE + '/fonts/*.ttf'): fm.fontManager.addfont(f)
FONT = 'Inter' if any(q.name == 'Inter' for q in fm.fontManager.ttflist) else 'DejaVu Sans'
W = 7.16                                           # IEEE two-column width, inches
INK, NAVY, BRICK, OCHRE, SAGE, SLATE, PLUM, SAND, STONE, RULE = '#1C2733', '#2B4A78', '#A23B2D', '#CF9A3A', '#5B8A69', '#4F7CA8', '#775783', '#F5EFE2', '#6F7375', '#DEDBD2'
GOLD, DIM, PAPER = '#8A5F12', '#4A5054', '#FCFAF5'     # dark ochre for lines and text, grey text, box fill
FOUR = [BRICK, OCHRE, SAGE, SLATE]                 # the four inks of the map
FS, FM_, FL = 7.8, 8.4, 9.6                        # ticks and notes, labels, panel letters (body text: 10 pt)
mpl.rcParams.update({'font.family': FONT, 'font.size': FS, 'axes.labelsize': FM_, 'axes.titlesize': FM_, 'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS, 'axes.edgecolor': INK, 'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.0, 'ytick.major.size': 2.0, 'xtick.major.pad': 1.6, 'ytick.major.pad': 1.6, 'axes.labelpad': .3, 'axes.titlepad': 3.0, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'legend.handlelength': 1.4, 'legend.handletextpad': .45, 'legend.borderaxespad': .2, 'legend.labelspacing': .25, 'legend.columnspacing': 1.0, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'mathtext.fontset': 'custom', 'mathtext.rm': FONT, 'mathtext.it': FONT + ':italic', 'mathtext.bf': FONT + ':bold', 'savefig.dpi': 400, 'figure.dpi': 110, 'lines.solid_capstyle': 'round', 'axes.unicode_minus': True})
NAMES = dict(work='Workplaces', school='School CO$_2$', museum='Museum stores', valley='Alpine valley', snow='Snow basin', traffic='Freeways', heat='Heat meters', homes='Home power')
SHORT = dict(work='Work-\nplaces', school='School\nCO$_2$', museum='Muse-\nums', valley='Alpine\nvalley', snow='Snow\nbasin', traffic='Free-\nways', heat='Heat\nmeters', homes='Home\npower')
ORDER = ['heat', 'museum', 'work', 'school', 'valley', 'snow', 'homes', 'traffic']
NC = dict(heat='#A23B2D', museum='#C26A24', work='#B1831A', school='#72833A', valley='#3F8069', snow='#4A86B5', homes='#38568C', traffic='#775783')
NM = dict(heat='o', museum='s', work='^', school='D', valley='v', snow='P', homes='X', traffic='h')      # one marker for each network
MS = dict(heat=1., museum=.92, work=1.08, school=.86, valley=1.08, snow=1.14, homes=1.10, traffic=1.12)  # equal visual size
LIGHT = mc.LinearSegmentedColormap.from_list('light', ['#FCFAF4', '#EDF0EE', '#D9E3E8', '#C1D3DF', '#A8C2D5'])   # tables and maps: always dark text on top
BLUSH = mc.LinearSegmentedColormap.from_list('blush', ['#FBF0EB', '#F4D8CE', '#EBBDAF'])


def shade(c, k):
    """k in -1..1: darker or lighter version of an ink."""
    r = np.array(mc.to_rgb(c)); return tuple(r + (1 - r) * k) if k >= 0 else tuple(r * (1 + k))


def letter(ax, s, dx=-.02, dy=1.02, fig=None):
    """Bold panel letter outside the axes, top left; dx in inches."""
    b = ax.get_position(); f = ax.figure; w, h = f.get_size_inches()
    f.text(b.x0 + dx / w, b.y1 + (dy - 1) * b.height + .015 / h, s, fontsize=FL, fontweight='bold', ha='left', va='bottom', color=INK)


def head(ax, s, x=0, **k):
    ax.set_title(s, loc='left', fontsize=FM_, fontweight='medium', x=x, **k)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True); fig.savefig(f'{OUT}/{name}.pdf'); fig.savefig(f'{OUT}/{name}.png', dpi=400) if os.environ.get('FC_PNG') else None; w, h = fig.get_size_inches(); print(name, f'{w:.2f} x {h:.2f} in, ratio {w / h:.2f}'); plt.close(fig)


def lgt(p): p = np.clip(np.asarray(p, float), .5, 99.97); return np.log10(p / (100 - p))
