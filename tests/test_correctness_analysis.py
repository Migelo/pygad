"""Regression tests for latent bugs fixed in modernisation step 3 (analysis).

Each test fails on the code before the fix (see the docstrings).
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import pygad as pg
from pygad import UnitArr
from pygad.analysis import vpfit

SNAP = Path(pg.environment.module_dir) / "snaps" / "snap_M1196_4x_470"


# --- line fitting -------------------------------------------------------------

def test_fit_profiles_importable():
    """It imported `physics` / `utils` of the external pygadfit scripts at
    module level, so it could not be imported at all."""
    import pygad.analysis.fit_profiles  # noqa: F401


@pytest.mark.parametrize("module", ["vpfit", "fit_profiles"])
def test_equivalent_width_counts_every_pixel(module):
    """The last pixel was dropped and the last-but-one counted twice."""
    import importlib

    EW = importlib.import_module(f"pygad.analysis.{module}").EquivalentWidth
    waves = np.arange(5.0)
    assert EW([1.0, 0.5, 0.5, 0.5, 0.5], waves) == pytest.approx(2.0)
    assert EW([0.5, 1.0, 1.0, 1.0, 1.0], waves) == pytest.approx(0.5)
    assert EW([1.0, 1.0, 1.0, 1.0, 0.5], waves) == pytest.approx(0.5)
    # non-uniform grid: pixel widths are half the distance of the neighbours
    assert EW([0.0, 0.0, 0.0], [0.0, 1.0, 3.0]) == pytest.approx(1 + 1.5 + 2)
    # units are those of `waves`, which may be a UnitArr
    assert EW([0.0, 0.0], UnitArr([1.0, 2.0], "Angstrom")) == pytest.approx(2.0)


def test_reduced_chisq():
    """Exactly fitted pixels were left out of the mean (count_nonzero), and a
    perfect fit gave 0/0 = nan."""
    from pygad.analysis.fit_profiles import _reduced_chisq

    assert _reduced_chisq([0.0, 1.0, 2.0]) == pytest.approx(5 / 3)
    assert _reduced_chisq(np.zeros(4)) == 0.0
    # masked pixels are excluded from sum and count
    assert _reduced_chisq([1.0, 7.0, 3.0], valid=[True, False, True]) == 5.0
    assert _reduced_chisq([1.0], valid=[False]) == 0.0


def test_merge_close_regions_chains():
    """A merged region was not re-checked against the next one."""
    from pygad.analysis.fit_profiles import _merge_close_regions

    regions = [[10, 20], [15, 25], [24, 35], [34, 50], [49, 60]]
    assert _merge_close_regions(regions) == [[10, 60]]
    assert _merge_close_regions([[0, 5], [20, 30], [33, 40]]) == [[0, 5], [20, 40]]
    assert _merge_close_regions([]) == []
    # a region contained in the previous one does not shrink it
    assert _merge_close_regions([[0, 50], [10, 20]]) == [[0, 50]]


def test_vpfit_returns_the_best_fit_and_its_errors():
    """The result was shifted by up to 0.02 in each parameter (at random), and the
    errors were too large by the square root of half the number of pixels."""
    true = np.array([13.5, 30.0, 1215.67])      # log N, b, wavelength
    l = np.linspace(1214.5, 1216.8, 400)
    sigma = 0.02

    def flux(p):
        return np.exp(-vpfit.model_tau(vpfit.lines["H1215"], p, l))

    noisy = flux(true) + np.random.default_rng(0).normal(0.0, sigma, len(l))
    first, second = (vpfit.fit_profiles("H1215", l, noisy, np.full(len(l), sigma))
                     for _ in range(2))
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])

    steps = np.diag([1e-3, 1e-2, 1e-4])
    jac = np.array([(flux(true + d) - flux(true - d)) / (2 * d.sum()) for d in steps])
    expected = np.sqrt(np.diag(np.linalg.inv(jac @ jac.T))) * sigma
    errors = [first[key].item() for key in ("dN", "db", "dl")]
    np.testing.assert_allclose(errors, expected, rtol=0.1)
    fitted = [first[key].item() for key in ("N", "b", "l")]
    assert np.all(np.abs(fitted - true) < 4 * expected)


def test_vpfit_default_bounds_are_immutable():
    import inspect

    params = inspect.signature(vpfit.fit_profiles).parameters
    for name in ("logN_bounds", "b_bounds"):
        assert isinstance(params[name].default, tuple)


# --- halos --------------------------------------------------------------------

def _halo(mass, x):
    return SimpleNamespace(mass=UnitArr(float(mass), "Msol"),
                           com=UnitArr([float(x), 0.0, 0.0], "kpc"))


def test_most_massive_progenitor_uses_three_distinct_halos(monkeypatch):
    """The `continue` meant to skip already found halos only continued the
    inner loop, so the closest halo was taken three times and its common
    mass counted thrice -- returning A instead of B here."""
    from pygad.analysis import halo as halo_mod

    h0 = _halo(100, 0)
    A, B, C, tiny = _halo(50, 1), _halo(60, 2), _halo(100, 3), _halo(5, 0.5)
    common = {id(A): 40.0, id(B): 45.0, id(C): 15.0, id(tiny): 0.0}
    monkeypatch.setattr(halo_mod, "_common_mass",
                        lambda h, h0_, s: UnitArr(common[id(h)], "Msol"))
    assert halo_mod.find_most_massive_progenitor(None, [A, B, C, tiny], h0) is B


def test_most_massive_progenitor_is_quiet(monkeypatch, capsys):
    from pygad.analysis import halo as halo_mod

    h0, A = _halo(100, 0), _halo(90, 1)
    monkeypatch.setattr(halo_mod, "_common_mass",
                        lambda h, h0_, s: UnitArr(80.0, "Msol"))
    assert halo_mod.find_most_massive_progenitor(None, [A], h0) is A
    assert capsys.readouterr().out == ""


# --- absorption spectra -------------------------------------------------------

class _Stop(Exception):
    pass


def test_column_width_defaults_to_the_bin_size(monkeypatch):
    """`spatial_res == extent / N` (comparison) kept the requested resolution
    instead of the actual bin size, which is also the default column width."""
    s = pg.Snapshot(str(SNAP))
    captured = {}

    def fake_SPH_to_3Dgrid(sub, qty, **kwargs):
        captured.update(kwargs)
        raise _Stop

    monkeypatch.setattr(pg.binning, "SPH_to_3Dgrid", fake_SPH_to_3Dgrid)
    old = pg.environment.verbose
    pg.environment.verbose = pg.environment.VERBOSE_QUIET
    try:
        with pytest.raises(_Stop):
            pg.analysis.mock_absorption_spectrum_of(
                s, UnitArr([34800.0, 35566.0], "ckpc/h_0"), line="H1215",
                vel_extent=UnitArr([2000.0, 3500.0], "km/s"), method="column",
                # 2000 / 10 = 200 < 1000 bins: N is raised to 1000, i.e. the
                # bins (and hence the column) are 2 ckpc/h_0 wide, not 10
                spatial_extent=UnitArr([34000.0, 36000.0], "ckpc/h_0"),
                spatial_res=UnitArr(10.0, "ckpc/h_0"), pad=7)
    finally:
        pg.environment.verbose = old
    extent = captured["extent"].in_units_of("ckpc/h_0", subs=s)
    assert captured["Npx"][2] == 1000
    # the column is (1 + 4 pad) column widths wide
    assert float(extent[0, 1] - extent[0, 0]) == pytest.approx(29 * 2.0)
