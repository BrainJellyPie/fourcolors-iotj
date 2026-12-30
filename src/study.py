"""Loads the networks and trains or reads the models of the installation period."""
import os, time, pickle, warnings
warnings.filterwarnings('ignore')
import numpy as np
import data, tags
from model import Net, StepModel, Commission
CACHE = os.environ.get('FC_CACHE', '.')


def series(name):
    """Readings X[T, N, Q], slots per day P, resolution q, weekday of each slot, and lengths T0 and Tt of installation and operation in slots."""
    f = f'{CACHE}/series_{name}.npz'
    if not os.path.exists(f):
        if name == 'hospital': X, P, q, ix = data.hospital(); T0, Tt = 1440, 720
        elif name == 'freiburg': X, P, q, ix = data.freiburg(); X, ix = X[-2160:], ix[-2160:]; T0, Tt = 1440, 720
        elif name == 'co2': X, P, q, ix = data.co2(); T0, Tt = 1440, 720
        elif name == 'load': X, P, q, ix = data.load(); T0, Tt = 28 * 96, 672
        else: raise KeyError(name)
        np.savez_compressed(f, X=X[-(T0 + Tt):], P=P, q=q, wk=np.array(ix.weekday)[-(T0 + Tt):], T0=T0, Tt=Tt)
    z = np.load(f); return z['X'], int(z['P']), z['q'], z['wk'], int(z['T0']), int(z['Tt'])


def commission(name, seed=0, NB=8, NP=4, ver='a', maxN=128, X=None, steps=1500, n_ref=360, **kw):
    """Installation of one network: prediction model, confusion graph, and code table, kept in FC_CACHE.  seed: repetition."""
    f = f'{CACHE}/com_{name}_{seed}_{ver}.pkl'
    if os.path.exists(f): return pickle.load(open(f, 'rb'))
    if X is None:
        X, P, q, wk, T0, Tt = series(name)
        if X.shape[1] > maxN: X = X[:, np.sort(np.random.default_rng(2026 + seed).permutation(X.shape[1])[:maxN])]
    else: X, P, q, wk, T0, Tt = X
    t = time.time(); net = Net(X, T0, P, q, week=wk); sm = StepModel(net, seed, steps=steps, **kw); cm = Commission(net, sm, n_ref=n_ref, seed=seed)
    ed = tags.value_edges(net, NB); K = cm.confusion(NP, ed); tab, D = tags.nested_table(K, P, net.N, seed)
    out = dict(net=net, sm=sm, cm=cm, ed=ed, K=K, tab=tab, D=D, sec=time.time() - t)
    pickle.dump(out, open(f, 'wb')); return out


def losses(Tt, N, p, seed):
    """Independent losses with probability p, True for a lost message."""
    return np.random.default_rng(1000 + seed).random((Tt, N)) < p
