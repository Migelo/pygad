"""Regression tests for latent bugs fixed in modernisation step 3 (core).

Each test fails on the code before the fix (see the docstrings).
"""
import ast
import copy
import importlib
import io
import runpy
import sys
from ctypes import c_int
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import pygad as pg
from pygad.gadget import lowlevel_file

REPO = Path(__file__).resolve().parents[1]
SNAP = Path(pg.environment.module_dir) / "snaps" / "snap_M1196_4x_470"


# --- gadget IO ---------------------------------------------------------------

def _header_of_test_snapshot():
    pg.auxdata.fetch("snaps")   # opened directly below, not via pygad
    with open(SNAP, "rb") as f:
        gformat, endianness = lowlevel_file.get_format_and_endianness(f)
        return lowlevel_file.read_header(f, gformat, endianness), gformat, endianness


def test_header_roundtrip_with_more_than_2_31_particles():
    """N_part was written as signed '6i' but read as unsigned '6I': more than
    2**31-1 particles of one type raised struct.error on writing."""
    header, gformat, endianness = _header_of_test_snapshot()
    header["N_part_all"][1] = 3_000_000_000
    header["N_part"][1] = 2**32 - 1
    buf = io.BytesIO()
    lowlevel_file.write_header(buf, header, gformat, endianness)
    buf.seek(0)
    back = lowlevel_file.read_header(buf, gformat, endianness)
    assert back["N_part_all"][1] == 3_000_000_000
    assert back["N_part"][1] == 2**32 - 1


def test_block_inferring_with_known_dimension_and_dtype():
    """`el_size == ...` (comparison) left el_size unbound when both the
    dimension and the dtype of a block are known."""
    header = {"N_part": [10, 20, 0, 0, 5, 0]}
    block = lowlevel_file.BlockInfo(
        name="TEST", dtype=np.dtype("float32"), dimension=3, ptypes=None,
        start_pos=0, size=(10 + 5) * 3 * 4)
    combis = lowlevel_file._block_inferring(block, header)
    assert combis != "delete"
    assert list(block.ptypes) == [True, False, False, False, True, False]


# --- binning / octree / C library ----------------------------------------------

@pytest.mark.parametrize("shape", [(21,), (15, 17), (9, 10, 11)])
def test_smooth_any_dimension(shape):
    """smooth() reshaped the kernel to (pxs, pxs), i.e. only 2D grids worked."""
    from pygad.binning.core import smooth

    grid = np.zeros(shape)
    grid[tuple(n // 2 for n in shape)] = 1.0
    out = smooth(grid, 2.0, kernel=lambda d: np.exp(-0.5 * d**2))
    assert out.shape == grid.shape
    assert out.sum() == pytest.approx(1.0)      # normalised kernel
    assert out.max() < 1.0                       # and it actually smoothed


def test_get_octree_in_region_restype():
    """`restypes` (typo) silently set a meaningless attribute."""
    from pygad.C import cpygad

    assert cpygad.get_octree_in_region.restype is c_int
    assert not hasattr(cpygad.get_octree_in_region, "restypes")


def test_python_octree_talky_message(capsys):
    """The TALKY message used an undefined name `s` (NameError)."""
    pos = np.random.default_rng(1).random((50, 3))
    old = pg.environment.verbose
    pg.environment.verbose = pg.environment.VERBOSE_TALKY
    try:
        tree = pg.octree.octree.Octree(pos)
    finally:
        pg.environment.verbose = old
    assert "build a Octree with 50 positions" in capsys.readouterr().out
    assert pg.octree.octree.count_particles(tree) == 50


# --- physics / transformation / utils ----------------------------------------

def test_sigma_8_setter():
    """The setter asserted the undefined name `sigma_8` (NameError)."""
    cosmo = pg.physics.WMAP7()
    assert cosmo.sigma_8 == pytest.approx(0.810)
    cosmo.sigma_8 = 0.9
    assert cosmo.sigma_8 == 0.9
    with pytest.raises(AssertionError):
        cosmo.sigma_8 = -1.0


def test_transformation_post_and_copy():
    """`prost`/`_prost` typos: NameError for post=..., AttributeError on copy."""
    def hook(name, snap):
        pass

    t = pg.Transformation({"pos": lambda block: block}, post=[hook])
    cp = copy.copy(t)
    assert cp._post == [hook] and cp._post is not t._post


@pytest.mark.parametrize("trafo", [pg.Translation([1.0, 2.0, 3.0]),
                                   pg.Rotation(np.eye(3))])
def test_trafo_copy(trafo):
    """The first `copy` definitions recursed forever (shadowed, now removed)."""
    cp = trafo.copy()
    assert type(cp) is type(trafo) and cp is not trafo


def test_rotation_by_block_name():
    s = pg.Snapshot(str(SNAP))
    before = s["pos"][:3].copy()
    pg.Rotation(np.eye(3))._apply_to_block("pos", s)
    assert np.all(s["pos"][:3] == before)


def test_devnull_read_raises_oserror():
    """read() lacked `self`: read(n) raised a TypeError instead."""
    with pytest.raises(OSError):
        pg.utils.DevNull().read(10)


def test_colormaps_module_reimport():
    """Re-registering the colormaps (reload, multiprocessing) raised ValueError."""
    import pygad.plotting.colormaps as cm

    importlib.reload(cm)


# --- scripts ------------------------------------------------------------------

def _load_function(path, name, **globs):
    tree = ast.parse(Path(path).read_text())
    func = next(n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = dict(globs)
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(path), "exec"),
         namespace)
    return namespace[name]


@pytest.mark.parametrize("given", ["job.py", "job"])
def test_gcache_load_command_py_suffix(tmp_path, given):
    """`script_file[:-3] != '.py'` was always true: 'job.py' -> 'job.py.py'."""
    (tmp_path / "job.py").write_text(
        "# gcache3-process:\nresult = 42\n# gcache3-end:\n")
    load_command = _load_function(
        REPO / "pygad" / "cmdtool" / "gCache.py", "load_command",
        sys=sys, args=SimpleNamespace(verbose=False))
    command = load_command(str(tmp_path / given))
    assert "if snap_exec == 'process':" in command
    assert "result = 42" in command


def test_gconv_default_format():
    """default=470 was no valid choice and crashed on `args.format.lower()`."""
    parser = runpy.run_path(str(REPO / "bin" / "gconv"))["parser"]
    args = parser.parse_args(["in", "out"])
    assert args.format in ["1", "2", "3", "hdf5", "HDF5"]


@pytest.mark.parametrize("script", ["bin/gCache3", "bin/gCatalog3",
                                    "bin/gStarform3", "pygad/cmdtool/gCache.py"])
def test_scripts_use_sys_exit(script):
    """The site-builtin `exit()` is meant for the interactive interpreter."""
    tree = ast.parse((REPO / script).read_text())
    bare = [n.lineno for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            and n.func.id in ("exit", "quit")]
    assert bare == []


def test_age_from_form_keeps_the_sign_of_times():
    """abs(), meant for the negative scale factors of IllustrisTNG's wind
    particles, also made stars older than the simulation younger than it."""
    from pygad.snapshot.derive_rules import age_from_form

    ages = age_from_form(pg.UnitArr([-2.0, 0.0, 1.0], "Gyr"), subs={},
                         cosmic_time="3 Gyr", units="Gyr")
    np.testing.assert_allclose(ages, [5.0, 3.0, 2.0])

    cosmo = pg.physics.Planck2013()
    subs = {"a": 0.9, "z": pg.physics.a2z(0.9)}
    wind, star = (age_from_form(pg.UnitArr([a], "a_form"), subs=subs, cosmo=cosmo)
                  for a in (-0.5, 0.5))
    np.testing.assert_allclose(wind, star)
