"""Shared by all experiments.  Each job writes one small JSON file in FC_RES and is skipped if this file exists."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, time, traceback, numpy as np
import study as st, baselines as bl, tags, model, core
from model import decode, score
RES = os.environ.get('FC_RES') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
_S = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'settings.json'))); NETS = _S['networks']; DESIGN = _S['design_networks']; JOBS = {}      # name of a job -> function


def out(kind, key, d):
    os.makedirs(f'{RES}/{kind}', exist_ok=True); json.dump(d, open(f'{RES}/{kind}/{key}.json', 'w'), default=float); return f'{kind} {key} done'


def have(kind, key): return os.path.exists(f'{RES}/{kind}/{key}.json')


def load_(kind, key): return json.load(open(f'{RES}/{kind}/{key}.json')) if have(kind, key) else None


def dec(S, tg, lost, **kw):
    """Decodes one network with the tags tg.  now: decision at the end of the slot, settled: decision after 12 further slots, bits: average tag length."""
    r = decode(S['net'], S['sm'], tg, lost, **kw); L = tg.length(len(lost))
    return dict(now=100 * score(S['net'], r['now'], lost)[0], settled=100 * score(S['net'], r['settled'], lost)[0], bits=float(L[~lost].mean())), r


def bursts(Tt, N, p, mean, seed):
    """Losses in bursts: two-state Markov chain with loss rate p and the given mean burst length in slots."""
    rg = np.random.default_rng(900 + seed); L = np.zeros((Tt, N), bool); s = rg.random(N) < p; out_ = 1 / mean; in_ = p * out_ / (1 - p)
    for t in range(Tt): L[t] = s; s = np.where(s, rg.random(N) > out_, rg.random(N) < in_)
    return L


def lookalikes(S):
    """Expected number of look-alikes of each message in the installation period: sum of the swap probabilities (7) over the other sensors."""
    cm = S['cm']; R = []
    for k in np.linspace(0, len(cm.ts) - 1, min(150, len(cm.ts))).astype(int):
        L = cm.loglik(k); d = np.diag(L); w = 1 / (1 + np.exp(np.clip(d[:, None] + d[None] - L - L.T, -40, 40))); np.fill_diagonal(w, 0); R.append(w.sum(1))
    return np.array(R)


def run(a):
    """a: (name of the job, its arguments)"""
    k, *r = a; c = time.time()
    try: return f'{JOBS[k](tuple(r))} ({time.time() - c:.0f} s)'
    except Exception as ex: return f'FAILED {a}: {ex} {traceback.format_exc()[-600:]}'
