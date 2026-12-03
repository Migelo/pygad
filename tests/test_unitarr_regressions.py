"""UnitArr regressions that the doctests could not catch.

The unit_arr doctests had not run since ``pygad.units`` resolved to the
``units.py`` module (fixed with the explicit imports), and the numeric doctest
checker ignores everything but the numbers in an output -- units included.
"""
from pathlib import Path

import numpy as np
import pytest

import pygad as pg
from pygad import UnitArr

SNAP = Path(pg.environment.module_dir) / "snaps" / "snap_M1196_4x_470"


def test_pygad_units_is_the_package():
    import pygad.units

    assert pg.units is pygad.units
    assert pg.units.UnitArr is UnitArr
    # names that `pg.units` (then the units.py module) offered stay available
    assert pg.units.Fraction(1, 3) == pg.units.units.Fraction(1, 3)
    assert pg.units.Unit("kpc") == pg.Unit("kpc")


@pytest.mark.parametrize("func, kwargs, expected", [
    (np.ptp, {}, 7.0),
    (np.ptp, {"axis": 1}, [3.0, 6.0]),
])
def test_np_ptp_keeps_units(func, kwargs, expected):
    """NumPy 2 no longer delegates np.ptp to the method: units were dropped."""
    a = UnitArr([[1.0, 4.0], [2.0, 8.0]], "kpc")
    res = func(a, **kwargs)
    assert isinstance(res, UnitArr) and res.units == pg.Unit("kpc")
    assert np.allclose(res, expected)


def test_scalar_conversion_of_single_element_arrays():
    """NumPy 2.5 raises for float()/int() of arrays with ndim > 0."""
    assert float(UnitArr([2.4], "km")) == 2.4
    assert float(UnitArr([[1.2]], "km/cm")) == pytest.approx(1.2e5)
    assert int(UnitArr([3.7], "km")) == 3
    with pytest.raises(TypeError):
        float(UnitArr([1.0, 2.0], "km"))


def test_convert_view_relabels_the_base():
    """convert_to() on a view scaled the whole base array, but only the view
    got the new units."""
    v = UnitArr([1.5, -2.0, 3.0], "km/h")
    v[:2].convert_to("m/s")
    assert v.units == pg.Unit("m/s")
    assert np.allclose(v, np.array([1.5, -2.0, 3.0]) / 3.6)


def test_convert_family_block_keeps_snapshot_consistent():
    """s.gas['pos'].convert_to(...) converted the positions of *all* particles
    while every block kept reporting the old units."""
    s = pg.Snapshot(str(SNAP))
    expected = s["pos"].in_units_of("kpc", subs=s).view(np.ndarray).copy()
    s.gas["pos"].convert_to("kpc")
    for sub in (s, s.gas, s.dm, s.stars):
        assert sub["pos"].units == pg.Unit("kpc")
    assert np.allclose(s["pos"].view(np.ndarray), expected)
