"""pygad's diagnostics go through the 'pygad' logger (they were print()s)."""
import logging

import pytest

import pygad as pg
from pygad import environment as env


@pytest.fixture
def verbosity():
    old = env.verbose
    yield
    env.verbose = old


@pytest.fixture
def records():
    """Collect the records of the pygad logger (besides printing them)."""
    class Collect(logging.Handler):
        def __init__(self):
            super().__init__()
            self.records = []

        def emit(self, record):
            self.records.append(record)

    handler = Collect()
    env.logger.addHandler(handler)
    yield handler.records
    env.logger.removeHandler(handler)


def test_messages_go_to_stdout_like_print(capsys):
    env.log(env.VERBOSE_NORMAL, "reading", 3, "blocks...", end=" ")
    env.log(env.VERBOSE_NORMAL, "done.")
    env.log(env.VERBOSE_NORMAL)
    assert capsys.readouterr() == ("reading 3 blocks... done.\n\n", "")


def test_standard_logging_levels(records):
    env.log(env.VERBOSE_TACITURN, "a")
    env.log(env.VERBOSE_NORMAL, "b")
    env.log(env.VERBOSE_TALKY, "c")
    assert [(r.levelno, r.getMessage()) for r in records] == [
        (logging.INFO, "a"), (logging.INFO, "b"), (logging.DEBUG, "c")]


def test_records_name_the_caller(records):
    def caller():
        env.log(env.VERBOSE_NORMAL, "x")

    caller()
    assert records[-1].funcName == "caller"
    assert records[-1].name == "pygad"


def test_logger_level_silences(capsys):
    env.logger.setLevel(logging.WARNING)
    try:
        env.log(env.VERBOSE_NORMAL, "hidden")
    finally:
        env.logger.setLevel(logging.DEBUG)
    assert capsys.readouterr().out == ""


def test_handler_can_be_replaced(capsys, tmp_path):
    path = tmp_path / "pygad.log"
    saved = env.logger.handlers[:]
    env.logger.handlers[:] = [logging.FileHandler(path)]
    try:
        env.log(env.VERBOSE_NORMAL, "to the file")
    finally:
        for h in env.logger.handlers:
            h.close()
        env.logger.handlers[:] = saved
    assert path.read_text() == "to the file\n"
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("level, shown", [
    (env.VERBOSE_QUIET, False),
    (env.VERBOSE_NORMAL, True),
])
def test_verbosity_still_decides(level, shown, verbosity, capsys):
    """A converted call site: the cooling table reports what it reads."""
    env.verbose = level
    pg.physics.cooling.Wiersma_CoolingTable(
        env.module_dir + "CoolingTables/z_0.000.hdf5")
    assert ("reading cooling tables from" in capsys.readouterr().out) == shown
