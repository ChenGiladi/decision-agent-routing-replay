"""Reproduce the archived analyses on a CPU."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SCRIPTS = ("generate_exact_worlds.py", "selection_replay.py", "replay.py",
           "pairing_strata.py", "routing_controls.py", "semantic_intervals.py",
           "sensitivity_replay.py", "family_replay.py",
           "seed_scale/replay_seed_scale.py", "semantic_support/verify.py")

if __name__ == "__main__":
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        sys.exit("Use ordinary Python with assertions enabled.")
    for script in SCRIPTS:
        print(f"Running {script}", flush=True)
        subprocess.run([sys.executable, "-B", str(ROOT / script)], cwd=ROOT, check=True)
    print("All reproduction checks passed.")
