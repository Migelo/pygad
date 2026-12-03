"""Lazy fetching of the auxiliary data (pygad.auxdata).

`import pygad` used to download ~860 MB of archives (cooling and ion tables,
SSP models, test snapshots); now each data set is fetched when first needed.
These tests serve synthetic archives from a file:// "release".
"""
import io
import subprocess
import sys
import tarfile

import pytest

import pygad as pg
from pygad import auxdata


def _make_archive(path, files):
    with tarfile.open(path, "w:gz") as tar:
        for name, content in files.items():
            data = content.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


@pytest.fixture
def release(tmp_path, monkeypatch):
    """A file:// release with a small 'snaps' archive and an empty data root."""
    rel = tmp_path / "release"
    rel.mkdir()
    _make_archive(rel / "snaps.tar.gz", {"snaps/a.txt": "A", "snaps/sub/b.txt": "B"})
    root = tmp_path / "pkg"
    root.mkdir()
    monkeypatch.setenv("PYGAD_DATA_BASE_URL", rel.as_uri())
    monkeypatch.setattr(auxdata, "_data_root", lambda: root)
    return rel, root


def test_import_does_not_fetch_data(tmp_path):
    """`import pygad` must not even load the download machinery."""
    code = ("import sys; "
            "sys.modules['tarfile'] = sys.modules['urllib.request'] = None; "
            "import pygad")
    # a fresh interpreter (outside the repository, so pygad is the installed one)
    res = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, cwd=tmp_path)
    assert res.returncode == 0, res.stderr


def test_fetch_on_first_use(release, capsys):
    _, root = release
    assert not auxdata.is_available("snaps")
    auxdata.ensure_for(root / "snaps" / "a.txt")
    assert (root / "snaps" / "a.txt").read_text() == "A"
    assert (root / "snaps" / "sub" / "b.txt").read_text() == "B"
    assert auxdata.is_available("snaps")
    assert "downloading snaps.tar.gz" in capsys.readouterr().err
    # nothing left over from the extraction
    assert sorted(p.name for p in root.iterdir()) == ["snaps"]


def test_present_data_is_not_fetched_again(release, monkeypatch):
    _, root = release
    auxdata.fetch("snaps")
    monkeypatch.setattr(auxdata, "_download_and_extract",
                        lambda f: pytest.fail(f"fetched {f} again"))
    auxdata.fetch("snaps")
    auxdata.ensure_for(root / "snaps" / "missing-file")  # data set present
    auxdata.ensure_for(root / "elsewhere" / "file")      # not a data set


def test_interrupted_extraction_leaves_nothing(release):
    rel, root = release
    (rel / "snaps.tar.gz").write_bytes(b"\x1f\x8b not really gzip")
    with pytest.raises((tarfile.TarError, OSError, EOFError)):
        auxdata.fetch("snaps")
    assert not auxdata.is_available("snaps")
    assert list(root.iterdir()) == []


def test_merge_into_existing_directory(release):
    _, root = release
    (root / "snaps").mkdir()
    (root / "snaps" / "a.txt").write_text("mine")
    # 'snaps' exists, so it counts as available: fetch explicitly
    auxdata._download_and_extract("snaps.tar.gz")
    assert (root / "snaps" / "a.txt").read_text() == "mine"   # kept
    assert (root / "snaps" / "sub" / "b.txt").read_text() == "B"


def test_unknown_data_set():
    with pytest.raises(KeyError):
        auxdata.fetch("nope")


@pytest.mark.parametrize("load", [pg.Snapshot, pg.gadget.FileReader])
def test_snapshot_loading_fetches_the_test_snapshots(release, load):
    _, root = release
    with pytest.raises(OSError, match="does not exist"):
        load(str(root / "snaps" / "no_such_snapshot"))
    assert auxdata.is_available("snaps")      # fetched before giving up


@pytest.fixture
def derived_state():
    """read_derived_rules() changes module-level state: restore it."""
    import copy

    from pygad.snapshot import derived

    saved = {name: copy.deepcopy(getattr(derived, name))
             for name in ("_rules", "general", "iontable")}
    yield derived
    for name, value in saved.items():
        getattr(derived, name).clear()
        getattr(derived, name).update(value)


def _derived_cfg(path, tabledir):
    path.write_text(f"""[general]
cache_derived = True
[iontable]
tabledir = {tabledir}
style = Oppenheimer new
pattern = lt<z>f100_i45
selfshield = False
ions = H I, O VI
[rules]
""")
    return str(path)


def test_ion_blocks_defined_before_tables_are_fetched(release, tmp_path, capsys,
                                                      derived_state):
    """The ion blocks used to be defined only if the tables were present at
    import time -- i.e. never with lazily fetched data."""
    _, root = release
    cfg = _derived_cfg(tmp_path / "derived.cfg", root / "iontbls" / "tbls-i45")
    rules = derived_state.read_derived_rules([cfg], delete_old=True)
    assert "HI" in rules and "OVI" in rules
    assert "Warning" not in capsys.readouterr().out


def test_missing_foreign_ion_tables_still_warn(tmp_path, capsys, derived_state):
    cfg = _derived_cfg(tmp_path / "derived.cfg", tmp_path / "my" / "tables")
    rules = derived_state.read_derived_rules([cfg], delete_old=True)
    assert "HI" not in rules
    assert "no ion table found" in capsys.readouterr().out
