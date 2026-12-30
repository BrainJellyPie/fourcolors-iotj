"""Evaluates the assignments that `factorial` stores (errors of the series, unusual changes, time of day) and saves the readings that the figures show."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from twosize import *


def figure_data():
    S = st.commission('hospital', 0); n = S['net']; lost = st.losses(n.T - n.T0, n.N, .05, 0); tg = make(S, lost, 'colored', 'rule', .25, 4, 0); np.savez_compressed(f'{RES}/two_hospital.npz', X=n.X[..., 0], T0=n.T0, P=n.P, D=S['D'], tab=S['tab'], a=float(tg.a[0] - tg.base[0]), length=tg.length(len(lost)))
    n = st.commission('traffic', 0)['net']; np.savez_compressed(f'{RES}/two_traffic.npz', X=n.X[..., 0], T0=n.T0, P=n.P)
    for k in NETS: np.savez_compressed(f'{RES}/law_{k}_0.npz', rivals=lookalikes(st.commission(k, 0)))


def harm():
    """Accuracy, strict accuracy, accuracy of the 5 % most unusual changes, and mean absolute error of the resulting series."""
    M = {}
    for name in NETS:
        for s in (0, 1, 2):
            net = st.commission(name, s)['net']; z = np.load(f'{RES}/factorial/{name}_{s}.npz'); lost = z['lost']; T0 = net.T0; Tt = len(lost); X = net.X[T0:T0 + Tt, :, 0]; rec = ~lost; long = z['long']; got = z['colored_rule']; r = {}
            ch = np.abs(X - net.X[T0 - 1:T0 + Tt - 1, :, 0] - net.prof[net.tod[T0:T0 + Tt]][..., 0]) / net.S[:, 0]; top = rec & (ch >= np.quantile(ch[rec], .95)); a, ok = score(net, got, lost)
            est = np.where(got >= 0, X[np.arange(Tt)[:, None], np.maximum(got, 0)], np.nan); r['ours'] = dict(acc=100 * a, strict=strict(got, lost), big=100 * float(np.nanmean(ok[top])), mae=float(np.nanmean(np.abs(est - X))), change=float(np.nanmean(np.abs(np.diff(X, axis=0)))))
            r['long_big'] = float(long[top].mean()); r['long_sent'] = float(long.mean()); r['long_received'] = float(long[rec].mean()); M[f'{name}_{s}'] = r
    json.dump(M, open(f'{RES}/harm.json', 'w'))


def moves():
    """Accuracy of the devices that `robust` swaps, in the same slots without the swap: [swapped devices, with swap, other devices, with swap]."""
    R = {}
    for name in NETS:
        net = st.commission(name, 0)['net']; N = net.N; z = np.load(f'{RES}/factorial/{name}_0.npz'); lost = z['lost']; w = np.random.default_rng(0).permutation(N)[:2 * max(1, round(.1 * N / 2))]; ok = score(net, z['colored_rule'].astype(int), lost)[1][len(lost) // 4:]; r = load_('robust', f'{name}_0')['moved']
        R[name] = (100 * np.nanmean(ok[:, w]), r['moved'], 100 * np.nanmean(np.delete(ok, w, 1)), r['others'], len(w))
    json.dump(R, open(f'{RES}/moves_base.json', 'w'), default=float)


def hours():
    """Freeway network by time of day: spread and change of the speeds, share of long frames, and errors."""
    net = st.commission('traffic', 0)['net']; T0 = net.T0; Tt = net.T - T0; X = net.X[..., 0]; hr = (net.tod[T0:T0 + Tt] * 24) // net.P; z = np.load(f'{RES}/factorial/traffic_0.npz'); lost = z['lost']; E = [score(net, z[k].astype(int), lost)[1] for k in ('random_turn', 'random_step', 'colored_rule')]
    iqr = np.subtract(*np.percentile(X[T0:T0 + Tt], [75, 25], axis=1)); ch = np.abs(X[T0:T0 + Tt] - X[T0 - 1:T0 + Tt - 1]).mean(1); R = []
    for h in range(0, 24, 3): m = (hr >= h) & (hr < h + 3); R.append([h, iqr[m].mean(), ch[m].mean()] + [100 * z[k][m][~lost[m]].mean() for k in ('long_event', 'long')] + [100 - 100 * np.nanmean(e[m]) for e in E])
    json.dump(R, open(f'{RES}/hours_traffic.json', 'w'), default=float)


if __name__ == '__main__':
    figure_data(); harm(); moves(); hours(); print('summaries done')
