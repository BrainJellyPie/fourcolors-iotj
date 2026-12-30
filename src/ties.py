"""Reduction of the identity entropy due to equal readings: a swap of two messages with the same reading is not an error, which removes log2(k!) bits
for each group of k equal readings."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pandas as pd
from scipy.special import gammaln


def tie_bits(V, q):
    """Average over slots of (1/N) * sum over groups of equal readings of log2(k!)."""
    r = []
    for v in np.round(np.asarray(V) / np.asarray(q)).astype(np.int64):
        _, c = np.unique(v.reshape(len(v), -1), axis=0, return_counts=True); r.append(gammaln(c + 1).sum() / np.log(2) / len(v))
    return float(np.mean(r))


if __name__ == '__main__':
    for n in NETS:
        if not have('ties', f'{n}_0'): S = st.commission(n, 0); print(out('ties', f'{n}_0', dict(ties=tie_bits(S['cm'].V, S['net'].q))))
    o = {}
    for m in (1, 2, 5, 10, 30, 60):
        f = f'{st.CACHE}/com_valley{m}_0_a.pkl'
        if os.path.exists(f): S = st.commission(f'valley{m}', 0); o[f'interval valley_{m}_0'] = tie_bits(S['cm'].V, S['net'].q)
    for n in ('school', 'valley', 'snow'):
        for lab in ('one', 'two'):
            f = f'{st.CACHE}/com_{n}_{lab}_0_a.pkl'
            if os.path.exists(f): S = st.commission(f'{n}_{lab}', 0); o[f'twoq {n}_{lab}'] = tie_bits(S['cm'].V, S['net'].q)
    for name in ('heat', 'homes', 'museum', 'traffic'):
        X, P, q, wk, T0, Tt = st.series(name)
        if name in ('heat', 'homes'):
            A = pd.read_pickle(f'{st.CACHE}/{name}_all.pkl'); A = A.loc[:, A.std() > 0]
            if name == 'homes': A = np.log10(np.maximum(A, 0) + .02); A = A.loc[:, A.std() > .02]
            X = (np.round(A.values[:T0 + Tt] / q[0]) * q[0])[..., None]
        for N in (32, 64, 128, 256, 512):
            if X.shape[1] < N: continue
            Y = X[:, np.random.default_rng(7).permutation(X.shape[1])[:N]]; o[f'scale {name}_{N}_0'] = tie_bits(Y[T0 - 14 * P:T0:max(1, 14 * P // 150)], q)
    print(out('ties', 'extra', o))
