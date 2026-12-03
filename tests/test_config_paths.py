"""Config readers must read the file they found, also for '~' paths.

They used to test ``exists(expanduser(path))`` but then call
``ConfigParser.read(path)`` with the *unexpanded* path, which ConfigParser
silently skips -- so a ``~/...`` config was "found" but never read (gadget
config: KeyError for the missing [general] section; units/derived: nothing
defined). The defaults also used ``os.getenv("HOME") + ...``, which raises a
TypeError when $HOME is unset.
"""
import shutil
from pathlib import Path

import pygad as pg
from pygad.snapshot.derived import read_derived_rules

CONFIG_DIR = Path(pg.environment.module_dir) / "config"


def _home_with_config(tmp_path, monkeypatch, name):
    home = tmp_path / "home"
    (home / ".config" / "pygad").mkdir(parents=True)
    shutil.copy(CONFIG_DIR / name, home / ".config" / "pygad" / name)
    monkeypatch.setenv("HOME", str(home))
    return f"~/.config/pygad/{name}"


def test_gadget_config_tilde_path_is_read(tmp_path, monkeypatch):
    cfg = _home_with_config(tmp_path, monkeypatch, "gadget.cfg")
    before = dict(pg.gadget.families)
    pg.gadget.read_config([cfg])  # raised KeyError('Section "general" ...')
    assert pg.gadget.families == before


def test_derived_rules_tilde_path_is_read(tmp_path, monkeypatch):
    cfg = _home_with_config(tmp_path, monkeypatch, "derived.cfg")
    rules = read_derived_rules([cfg])
    assert "temp" in rules  # empty rules when the file was skipped


def test_units_config_tilde_path_is_read(tmp_path, monkeypatch, capsys):
    cfg = _home_with_config(tmp_path, monkeypatch, "units.cfg")
    old = pg.environment.verbose
    pg.environment.verbose = pg.environment.VERBOSE_NORMAL
    try:
        pg.units.define_from_cfg([cfg], allow_redef=True, warn=False)
    finally:
        pg.environment.verbose = old
    assert 'reading units definitions from "units.cfg"' in capsys.readouterr().out
    assert float(pg.units.Unit("kpc").in_units_of("pc")) == 1000.0


def test_missing_config_raises(tmp_path):
    missing = str(tmp_path / "nope.cfg")
    for reader in (pg.gadget.read_config, read_derived_rules):
        try:
            reader([missing])
        except OSError as err:
            assert "does not exist" in str(err)
        else:
            raise AssertionError(f"{reader.__name__} accepted a missing file")
