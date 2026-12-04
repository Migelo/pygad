"""pytest setup: `pytest` runs tests/ and the doctests of pygad/ (pyproject.toml)."""
import os

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")

collect_ignore = [
    "pygad/cmdtool",        # a command line tool: runs when imported
    "pygad/mem_debug.py",   # usage sketches, not runnable examples
    "tests/QuickStart.py",  # the tutorial, run by tests/test_quickstart.py
]


def pytest_sessionstart(session):
    # the first import may download the auxiliary data: show its progress
    capture = session.config.pluginmanager.getplugin("capturemanager")
    with capture.global_and_fixture_disabled():
        import pygad  # noqa: F401


@pytest.fixture(autouse=True)
def _doctest_environment(request, monkeypatch):
    """The output that the doctests expect, whatever ran before them."""
    if not isinstance(request.node, pytest.DoctestItem):
        yield
        return

    import numpy as np

    from pygad import environment

    monkeypatch.setattr(environment, "verbose", environment.VERBOSE_NORMAL)
    # print NumPy scalars as 1.0, not np.float64(1.0)
    with np.printoptions(legacy="1.25"):
        yield
