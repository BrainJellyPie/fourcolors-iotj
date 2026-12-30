"""Shares of long frames for 99 % accuracy if a sensor with the same reading is also accepted, on a grid of 1/16: second and third repetition
(first repetition: `extra99` in twosize.py).  strict99.py and same99.py start their searches on the grid of 1/64 from these points."""
from twosize import *
G16 = 1 / 16


def cost3(a):
    name, b, seed = a; key = f'{name}_{b}_{seed}'
    if have('extra99', key): return key
    d0 = json.load(open(f'{RES}/extra99/{name}_{b}_0.json')); S = st.commission(name, seed); n = S['net']; D = S['D']; lost = st.losses(n.T - n.T0, n.N, .05, seed); acc = {}
    if b >= D: return out('extra99', key, dict(N=n.N, D=D, b=b, share=0., acc={}))
    def f(q):
        q = round(q / G16) * G16
        if q not in acc: acc[q] = 99.97 if q >= 1 else run_one(S, lost, 'colored', 'rule', q, b, seed)[0]['final']
        return acc[q]
    lo = np.floor(d0['share'] / G16 + 1e-9) * G16; hi = lo + G16
    if d0['share'] == 0:
        if f(0.) >= 99: hi = 0.
        else: lo, hi = 0., G16
    if hi > 0:
        while f(hi) < 99: lo, hi = hi, hi + G16
        while lo > 0 and f(lo) >= 99: lo, hi = lo - G16, lo
        y0, y1 = lgt_(f(lo)), lgt_(f(hi)); x = 0. if y0 >= lgt_(99.) else lo + (lgt_(99.) - y0) / max(y1 - y0, 1e-9) * (hi - lo)
    else: x = 0.
    return out('extra99', key, dict(N=n.N, D=D, b=b, share=float(x), acc={str(k): float(v) for k, v in sorted(acc.items())})) + f' {x:.3f}'


JOBS.update(cost3=cost3)
