"""Draws the figures with data into FC_FIG (default: RESULTS/figures).  python draw_all.py"""
import glob, os, runpy, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
for f in sorted(glob.glob(os.path.join(HERE, 'fig*.py'))): runpy.run_path(f)
