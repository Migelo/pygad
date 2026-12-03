"""format() / f-strings of UnitArr must agree with str() / '%s'.

The %-format -> f-string modernisation relies on this: numpy formats a 0-d
array as its bare number for an empty format spec, which silently dropped the
units from every converted ``'%s' % quantity``.
"""
import numpy as np
import pytest

import pygad as pg


@pytest.mark.parametrize(
    "value",
    [
        pg.UnitArr(1.5, "kpc"),
        pg.UnitArr(np.float32(0.1), "Msol"),
        pg.UnitScalar(2.5e12, "Msol"),
        pg.UnitArr([1.0, 2.0, 3.0], "km/s"),
        pg.UnitArr(np.arange(6, dtype=np.float32).reshape(2, 3), "kpc"),
        pg.UnitArr(3.0),  # no units
    ],
)
def test_empty_format_spec_equals_str(value):
    assert f"{value}" == str(value) == "%s" % (value,)  # noqa: UP031 -- comparing against %-formatting
    assert format(value) == str(value)


def test_units_kept_in_fstring():
    assert f"{pg.UnitArr(1.5, 'kpc')}" == "1.5 [kpc]"


@pytest.mark.parametrize("spec", [".2f", "g", ".3e", "10.4g", "+.1f"])
def test_numeric_format_spec_formats_the_number(spec):
    q = pg.UnitArr(1234.5678, "kpc")
    assert format(q, spec) == format(1234.5678, spec)
    # ... exactly like '%' formatting did
    assert format(q, spec) == ("%" + spec) % q


def test_numeric_format_spec_on_array_still_rejected():
    # unchanged numpy behaviour: no element-wise format specs for arrays
    with pytest.raises(TypeError):
        format(pg.UnitArr([1.0, 2.0], "kpc"), ".2f")
