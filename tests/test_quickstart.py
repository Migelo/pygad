"""The tutorial (tests/QuickStart.py) runs from start to end, plots included."""
import subprocess
import sys
from pathlib import Path

import pygad as pg


def test_quickstart(tmp_path):
    pg.auxdata.fetch("snaps")       # the tutorial opens them by relative path
    (tmp_path / "pygad").symlink_to(pg.environment.module_dir)
    script = Path(__file__).with_name("QuickStart.py")
    res = subprocess.run([sys.executable, str(script)], cwd=tmp_path,
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert (tmp_path / "phase_diagram.png").exists()
