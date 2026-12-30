"""Reads the saved results for the figures and tables."""
from style import *

def js(kind, key):
    f = f'{RES}/{kind}/{key}.json'
    return json.load(open(f)) if os.path.exists(f) else None


def reps(kind, n): return [r for r in (js(kind, f'{n}_{s}') for s in (0, 1, 2)) if r]


def equal(codes, b, key='final'):
    """Accuracy of colored or random tags with b bits in all frames, [network][repetition]."""
    return [[next(r[key] for r in d['rows'] if r['codes'] == codes and r['b'] == b) for d in reps('fixedcmp', n) if any(r['b'] == b for r in d['rows'])] for n in ORDER]


def frames_(key, q):
    """Accuracy with a share q of long frames, [network, repetition]."""
    return np.array([[next(r[key] for r in d['rows'] if r['share'] == q) for d in reps('frames', n)] for n in ORDER])


def fact(codes, choice, key='final'): return np.array([[next(r[key] for r in d['rows'] if r['codes'] == codes and r['choice'] == choice) for d in reps('factorial', n)] for n in ORDER])


EST = dict(neural='our prediction model', superglue='SuperGlue', gumbel='Sinkhorn', gbm='LightGBM', jpda='JPDA', mht='MHT', itransformer='iTransformer', patchtst='PatchTST', timemixer='TimeMixer', var='VAR', mt3='MT3', linker='linking by content')


CONST = dict(spatial='Correlation reuse', static='Constant random tag', truncated='Truncated address')


def four_bits():
    """Accuracy of the comparison methods with tags of 4 bits in all frames: {method: [network, repetition]}."""
    return {m: np.array([[js('main', f'main_{n}_{s}')[f'{m}|4']['settled'] for s in (0, 1, 2)] for n in ORDER]) for m in (*EST, *CONST)}
