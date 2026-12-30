"""Steps of the study and the jobs of each step.  python plan.py STEP [--networks work,valley] [--repetitions 0]"""
import argparse, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SET = json.load(open(os.path.join(HERE, '..', 'settings.json'))); NETS = SET['networks']; REPS = SET['repetitions']; DESIGN = SET['design_networks']
SIZES = ['homesN512', 'homesN256', 'trafficN256', 'homesN64', 'homesN32', 'trafficN64', 'trafficN32']; INTERVALS = [f'valley{m}' for m in (1, 2, 5, 10, 30, 60)]
HEAVY = (('loss', .1), ('loss', .2), ('loss', .3), ('loss', .4), ('burst', .1), ('burst', .3)); BITS = range(7)


def jobs(step, N, R):
    """Groups of jobs; the groups run one after the other, the jobs of a group in parallel.  Each entry: (module, [jobs])."""
    each = lambda k, *x: [(k, n, s, *x) for s in R for n in N]; first = lambda k, *x: [(k, n, 0, *x) for n in N]; T = 'twosize'
    if step == 'comparison': return [('frames', each('frames')), (T, each('fixedcmp', (2, 3, 4, 5, 6))), (T, each('factorial')), (T, each('rival')), ('estimators', each('estimators'))]
    if step == 'parts': return [(T, first('parts2')), (T, first('widths'))]
    if step == 'robustness': return [(T, first('robust')), ('gaps', first('gaps', (6,), HEAVY, '')), ('rivalloss', first('rivalloss')), (T, [('install', n, d, 0) for n in N for d in (7, 14, 60)]), (T, [('months', 0)])]
    if step == 'conditions': return [(T, [('conditions', c, 0) for c in SIZES + ['heatN32', 'museumN32'] + INTERVALS + ['school_two', 'valley_two', 'snow_two', 'snow_one']]), (T, [('sizes', c, 0) for c in SIZES + ['homes', 'traffic']])]
    if step == 'time': return [(T, [('dectime', 0)])]
    if step == 'cost': return [(T, [('extra99', n, b, 0) for b in BITS for n in N]), ('cost3', [('cost3', n, b, s) for s in R if s for n in N for b in BITS]), ('strict99', [('strict99', n, b, 0) for n in N for b in BITS]), ('strict99', [('strict99', n, b, s) for s in R if s for n in N for b in BITS]), ('strict99', each('strictfull') + each('unique')), ('same99', [('same99', n, b, s) for n in N for s in R for b in BITS])]
    if step == 'cost_sizes':
        import strict99_sizes as z
        return [('strict99_sizes', [('strictsize', c, q) for c, q in z.START.items()]), ('strict99_sizes', [('strictinst', n, 4, 0) for n in N if z.load_('strict99', f'{n}_4_0')['share'] > 0])]
    if step == 'design':
        import design_checks as d
        return [('design_checks', [('design', n, k) for n in DESIGN for k in d.CHECKS]), ('gaps', [('gaps', n, 0, (3, 4, 6), (('loss', .05),) + HEAVY[1:], '') for n in DESIGN])]
    raise SystemExit(f'unknown step {step}')


SCRIPTS = dict(prepare=['prepare.py', *NETS], train=['train.py'], train_main=['train.py', 'main'], train_conditions=['train.py', 'main', 'conditions'], entropy=['entropy_wt.py'], equal_readings=['ties.py'], shortened=['shortened.py'], cost_summary=['strict_summary.py'], summaries=['summaries.py'], figures=['../figures/draw_all.py'], tables=['../tables/make_tables.py'])


def work(a):
    module, job = a; __import__(module); from common import run; return run(job)


def execute(step, N=NETS, R=REPS):
    print('==', step, flush=True)
    if step in SCRIPTS:
        c = SCRIPTS[step]
        if step == 'prepare': c = [c[0]] + [n for n in N if not os.path.exists(f"{os.environ['FC_CACHE']}/series_{n}.npz")]
        if step.startswith('train'): c = c + (['main', 'design', 'conditions'] if step == 'train' else []) + ['--networks', ','.join(N), '--repetitions', ','.join(map(str, R))]
        if len(c) > 1 or step != 'prepare': subprocess.run([sys.executable, *c], cwd=HERE, check=True)
    else:
        import pool
        for module, J in jobs(step, N, R): pool.par(work, [(module, j) for j in J])


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('step'); a.add_argument('--networks', default=','.join(NETS)); a.add_argument('--repetitions', default=','.join(map(str, REPS))); o = a.parse_args()
    execute(o.step, o.networks.split(','), [int(r) for r in o.repetitions.split(',')])
