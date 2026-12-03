"""Replays the real-data validation drivers in tests/validation/real against the R results stored next to them.

Each driver drives the real PsyStat modules headlessly, parses the numbers the app displays and compares them with the
reference values produced by R (lavaan, psych, mclust, BayesFactor, glmnet, ...). No R installation is needed here; to
regenerate the references use tests/validation/README.md (or the manual "Validate against R" workflow)."""
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL = os.path.join(ROOT, "tests", "validation", "real")
DRIVERS = ["b1.py", "b1_all.py", "b2_all.py", "b2f.py", "b2g_cmp.py", "b3_cfa.py", "b3_efa.py", "b3_growth.py", "b3_sem.py"]


@pytest.mark.parametrize("driver", DRIVERS)
def test_matches_r(driver):
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PSY=os.path.join(ROOT, "psystat.py"))
    r = subprocess.run([sys.executable, driver], cwd=REAL, env=env, capture_output=True, text=True, timeout=1500)
    assert r.returncode == 0, r.stderr[-2000:]
    diff = [ln for ln in r.stdout.splitlines() if re.search(r"\bDIFF\b|\bFAIL\b", ln)]
    assert not diff, "\n".join(diff[:10])
    assert re.search(r"\bOK\b", r.stdout), "driver printed no comparisons"
