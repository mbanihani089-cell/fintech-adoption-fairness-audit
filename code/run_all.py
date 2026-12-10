"""Run the full replication in one Python session, in order.

Usage (from the repository root):
    python code/run_all.py
Place the two Findex microdata zip files in raw/ first (see README).
"""
import os, sys, runpy
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
for d in ("findex", "analysis", "analysis_v2", "figures_v2", ".cache"):
    os.makedirs(d, exist_ok=True)
scripts = sorted(f for f in os.listdir(here) if f[:2].isdigit() and f.endswith(".py"))
ns = {}
for s in scripts:
    print(f"\n===== {s} =====")
    ns = runpy.run_path(os.path.join(here, s), init_globals=ns)
