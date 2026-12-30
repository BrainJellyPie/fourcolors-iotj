"""Runs only the experiment on the cost of the identity in which the true sender is the only correct answer (99 % of the received messages).

    python run_true_sender_cost.py --raw RAW --cache CACHE --results RESULTS [--processes 2] [--steps STEP,STEP,...]

prepare, train_conditions  arrays, prediction models, confusion graphs, and code tables
cost                       smallest share of long frames for 8 networks, 0 to 6 free bits, and 3 repetitions; simulated unique addresses on the
                           same messages and losses; the same search if a sensor with the same reading is also accepted
cost_sizes                 other numbers of sensors, and thresholds from the installation period
cost_summary               collects and checks the entries and writes the means over the networks and over 0 to 7 free bits (strict_summary.json:
                           ours for the method, unique99 for the limit of unique addresses)"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_all

if __name__ == '__main__': run_all.main('prepare train_conditions cost cost_sizes cost_summary'.split())
