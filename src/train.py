"""Trains the prediction model and computes the confusion graph and the code table for each network and repetition, and for the conditions
with other numbers of sensors, other intervals, two quantities, and a year of operation.
python train.py [main] [design] [conditions] [--networks work,valley] [--repetitions 0]"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pandas as pd, data


def network(a):
    name, seed = a; S = st.commission(name, seed); return f"{name} {seed}: {S['net'].N} sensors, {S['D']} bits"


def size(a):
    """N sensors drawn at random; for heat meters and home power from the larger pool of the same data set."""
    name, N = a; X, P, q, wk, T0, Tt = st.series(name)
    if name in ('heat', 'homes'):
        A = pd.read_pickle(f'{st.CACHE}/{name}_all.pkl'); A = A.loc[:, A.std() > 0]
        if name == 'homes': A = np.log10(np.maximum(A, 0) + .02); A = A.loc[:, A.std() > .02]
        A = A.values[:T0 + Tt]; X = (np.round(A / q[0]) * q[0])[..., None]; Tt = min(Tt, 336); X = X[:T0 + Tt]; wk = wk[:T0 + Tt]
    X = X[:, np.random.default_rng(7).permutation(X.shape[1])[:N]]; S = st.commission(f'{name}N{N}', 0, X=(X, P, q, wk, T0, Tt), n_ref=360 if N <= 300 else 120); return f"{name} {N} sensors: {S['D']} bits"


def interval(a):
    """Reporting intervals of m minutes in the Alpine valley, from the series of the loggers with one value per minute."""
    m = a[0]; d = pd.read_pickle(f'{st.CACHE}/valley_1min.pkl').iloc[::m]; P = 1440 // m; T0 = 21 * P; Tt = int(min(7 * P, 1500)); X = np.round(d.interpolate(limit_direction='both').values[:T0 + Tt, :, None] / .1) * .1
    S = st.commission(f'valley{m}', 0, X=(X, P, [.1], np.array(d.index.weekday)[:T0 + Tt], T0, Tt)); return f"valley, {m} min: {S['net'].N} sensors"


def quantities(a):
    """The first quantity alone ('one') or both quantities ('two') of the sensors that measure both."""
    name, lab = a; z = dict(one=[0], two=[0, 1])[lab]; X, P, q, wk, T0, Tt = st.series(name + '2')
    if X.shape[1] > 128: X = X[:, np.sort(np.random.default_rng(2026).permutation(X.shape[1])[:128])]
    S = st.commission(f'{name}_{lab}', 0, X=(X[..., z], P, q[z], wk, T0, Tt)); return f"{name}, {lab}: {S['net'].N} sensors"


def year(a):
    """Workplaces with one installation period of 60 days followed by all remaining months."""
    d, P, q = data.workplaces(); d = d.loc[:, d.notna().mean() > .85].interpolate(limit_direction='both'); c = np.corrcoef(d.values.T); d = d.loc[:, [not (c[j, :j] > .99999).any() for j in range(d.shape[1])]]
    X = np.round(d.values[..., None] / .1) * .1; S = st.commission('year', 0, X=(X, P, q, np.array(d.index.weekday), 1440, len(X) - 1440)); return f"year: {S['net'].N} sensors"


JOBS.update(network=network, size=size, interval=interval, quantities=quantities, year=year)
MAIN = [('network', n, s) for s in (0, 1, 2) for n in ('work', 'school', 'museum', 'valley', 'snow', 'traffic', 'heat', 'homes')]; DES = [('network', n, 0) for n in DESIGN]
COND = [('size', n, N) for n, N in [('homes', N) for N in (32, 64, 256, 512)] + [('traffic', N) for N in (32, 64, 256)] + [('museum', 32), ('heat', 32)]] + [('interval', m) for m in (60, 30, 10, 5, 2, 1)] + [('quantities', n, q) for n, q in (('school', 'two'), ('valley', 'two'), ('snow', 'one'), ('snow', 'two'))] + [('year',)]
if __name__ == '__main__':
    import argparse, pool
    a = argparse.ArgumentParser(); a.add_argument('parts', nargs='*', default=['main', 'design', 'conditions']); a.add_argument('--networks', default=','.join(NETS)); a.add_argument('--repetitions', default='0,1,2'); o = a.parse_args(); N = o.networks.split(',')
    J = [j for j in MAIN if j[1] in N and str(j[2]) in o.repetitions.split(',')] if 'main' in o.parts else []; J += DES if 'design' in o.parts else []
    J += [j for j in COND if dict(interval='valley', year='work').get(j[0], j[1] if len(j) > 1 else '') in N] if 'conditions' in o.parts else []; pool.par(run, J)
