"""Checks in the four design networks: density in the same slot against the average density in the rule of the device, other values of the settings,
and the longest gap of the decoder under heavy losses."""
from gaps import *

CHECKS = dict(base=({}, {}, {}), average_density=(dict(crowd='average'), {}, {}), exponent_1=(dict(tail=1.), {}, {}), exponent_2=(dict(tail=2.), {}, {}), recovery_half=({}, dict(EPS1=.5), {}), alternations_5=({}, {}, dict(outer=5)), candidates_24=({}, {}, dict(Kmax=24)))


def design(a):
    """Accuracy with one long frame in four and one changed setting: (rule of the device, constants of the model, options of the decoder)."""
    name, k = a; key = f'{name}_{k}'
    if have('design', key): return key
    rule, const, opt = CHECKS[k]; S = st.commission(name, 0); n = S['net']; D = S['D']; lost = st.losses(n.T - n.T0, n.N, .05, 0); old = {c: getattr(model, c) for c in const}
    for c, v in const.items(): setattr(model, c, v)
    r = dec(S, tags.Nested(n, S['cm'], S['tab'], D, S['ed'], [4, D], a=0.0, **rule).meet(4 + .25 * (D - 4), lost), lost, **opt)[0]
    for c, v in old.items(): setattr(model, c, v)
    return out('design', key, r) + f" {r['settled']:.2f}"


JOBS.update(design=design)
