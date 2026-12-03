"""
Module for units and arrays with units.

Also doctest other parts of this sub-module:
    >>> import pygad.doctest as doctest
    >>> doctest.testmod(units)
    TestResults(failed=0, attempted=38)
    >>> doctest.testmod(unit_arr)
    TestResults(failed=0, attempted=85)
"""
__all__ = [
    # unit_arr
    'UnitArr', 'UnitQty', 'UnitScalar',
    # units
    'UnitError', 'define', 'set_latex_repr', 'undefine', 'undefine_all',
    'defined_units', 'define_from_cfg', 'Unit', 'Units', 'Fraction',
    'convertable',
]

from ..environment import module_dir
from . import unit_arr as unit_arr
from . import units as units
from .unit_arr import UnitArr, UnitQty, UnitScalar
from .units import (
    Fraction,
    Unit,
    UnitError,
    Units,
    convertable,
    define,
    define_from_cfg,
    defined_units,
    set_latex_repr,
    undefine,
    undefine_all,
)

define_from_cfg(
    [
        "./units.cfg",
        "~/.config/pygad/units.cfg",
        module_dir + "config/units.cfg",
    ]
)
