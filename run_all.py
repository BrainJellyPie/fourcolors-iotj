"""Runs all experiments of the article and writes its figures and tables.

    python run_all.py --raw RAW --cache CACHE --results RESULTS [--processes 2] [--steps STEP,STEP,...] [--networks work,valley] [--repetitions 0]

RAW: folder with the public files (README.md), CACHE: arrays and trained models, RESULTS: one small file for each job.
Finished jobs are skipped, so an interrupted run continues where it stopped.  --networks and --repetitions restrict the experiments to a quick test."""
import argparse, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = 'prepare train comparison parts robustness conditions cost cost_sizes cost_summary time entropy equal_readings shortened design summaries figures tables'.split()


def main(steps=STEPS):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('--raw', default=''); a.add_argument('--cache', required=True); a.add_argument('--results', default=os.path.join(HERE, 'results')); a.add_argument('--processes', default='2'); a.add_argument('--steps', default=','.join(steps)); a.add_argument('--networks', default=''); a.add_argument('--repetitions', default=''); o = a.parse_args()
    env = dict(os.environ, FC_RAW=os.path.abspath(o.raw) if o.raw else '', FC_CACHE=os.path.abspath(o.cache), FC_RES=os.path.abspath(o.results), FC_PROCESSES=o.processes, PYTHONPATH=os.path.join(HERE, 'src')); os.makedirs(o.cache, exist_ok=True); os.makedirs(o.results, exist_ok=True)
    more = (['--networks', o.networks] if o.networks else []) + (['--repetitions', o.repetitions] if o.repetitions else [])
    for s in o.steps.split(','): subprocess.run([sys.executable, 'plan.py', s, *more], cwd=os.path.join(HERE, 'src'), env=env, check=True)


if __name__ == '__main__': main()
