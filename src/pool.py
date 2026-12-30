"""Runs independent jobs in separate processes with one thread each (number of processes: FC_PROCESSES, default 2)."""
import os, multiprocessing as mp
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'): os.environ[v] = '1'


def par(fn, jobs, show=True):
    out = []
    with mp.get_context('spawn').Pool(int(os.environ.get('FC_PROCESSES', '2'))) as p:
        for o in p.imap_unordered(fn, jobs):
            out.append(o)
            if show: print(o, flush=True)
    bad = [o for o in out if str(o).startswith('FAILED')]
    if bad: raise SystemExit('\n'.join(map(str, bad)))
    return out
