#!/usr/bin/env python3
"""All tests of the framework that need neither the SDK nor a checkpoint:  python3 framework/tests/run_all.py     (numpy for one of them; about 20 seconds)

A test whose Python package is missing on this machine is reported as skipped, with the package, not as failed.

After a change in framework/ also: framework/tools/compile_key.py for every finished model (the program must be the recorded one), check_bpe.py with their tokenizers
after a change of serve/bpe.py, probe_channels.py with a new SDK, and smoke/ on a CS-3 after a change of the job script (alcf_job.py, run_guard.py).
"""
import re
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
bad, skipped = [], []
for t in sorted(here.glob("test_*.py")):
    r = subprocess.run([sys.executable, str(t)], check=False, capture_output=True, text=True)
    sys.stdout.write(r.stdout)
    missing = re.search(r"ModuleNotFoundError: No module named '([\w.]+)'", r.stderr)
    if r.returncode and missing:
        skipped.append(f"{t.name} (needs {missing[1]})")
    elif r.returncode:
        sys.stderr.write(r.stderr)
        bad.append(t.name)
if skipped:
    print("skipped: " + ", ".join(skipped))
print("FAILED: " + ", ".join(bad) if bad else "all other tests passed" if skipped else "all tests passed")
sys.exit(bool(bad))
