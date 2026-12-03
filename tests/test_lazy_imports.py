"""`import pygad` loads neither matplotlib nor the plotting sub-module."""
import subprocess
import sys


def _run(code, cwd):
    # a fresh interpreter (outside the repository, so pygad is the installed one)
    res = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, cwd=cwd)
    assert res.returncode == 0, res.stderr
    return res.stdout


def test_import_does_not_load_matplotlib(tmp_path):
    out = _run("import sys, pygad; "
               "print(sorted(m for m in sys.modules "
               "if m.split('.')[0] in ('matplotlib', 'pylab') "
               "or m.startswith('pygad.plotting')))", tmp_path)
    assert out.strip().splitlines()[-1] == "[]"


def test_plotting_is_loaded_on_first_use(tmp_path):
    out = _run("import sys, pygad; "
               "assert 'plotting' in dir(pygad); "
               "f = pygad.plotting.image; "
               "print(pygad.plotting is sys.modules['pygad.plotting'], "
               "'matplotlib' in sys.modules)", tmp_path)
    assert out.strip().splitlines()[-1] == "True True"
