'''
Some general (low-level) functions.

Also doctest other parts of this sub-module:
    >>> import pygad.doctest as doctest
    >>> doctest.testmod(utils)
    TestResults(failed=0, attempted=62)
    >>> doctest.testmod(safe_eval)
    TestResults(failed=0, attempted=11)
    >>> doctest.testmod(term)
    TestResults(failed=0, attempted=0)
    >>> doctest.testmod(geo)
    TestResults(failed=0, attempted=20)
'''
__all__ = [
    # safe_eval
    'iter_idents_in_expr', 'EvalError', 'Evaluator', 'eval',
    # term
    'strip_ansi', 'term_len', 'get_terminal_size',
    # utils
    'DevNull', 'static_vars', 'nice_big_num_str', 'float_to_nice_latex',
    'perm_inv', 'periodic_distance_to', 'sane_slice', 'is_consecutive',
    'rand_dir', 'ProgressBar', 'time_from_color_str', 'time_to_nice_str',
    'sec_to_nice_str', 'weighted_percentile',
    # geo
    'angle', 'dist', 'find_maxima_prominence_isolation',
]

# isort: skip_file
# (order matters: geo imports pygad.units, which needs the names above)
from . import safe_eval as safe_eval
from . import term as term
from . import utils as utils
from .safe_eval import EvalError, Evaluator, eval, iter_idents_in_expr
from .term import get_terminal_size, strip_ansi, term_len
from .utils import (
    DevNull,
    ProgressBar,
    float_to_nice_latex,
    is_consecutive,
    nice_big_num_str,
    perm_inv,
    periodic_distance_to,
    rand_dir,
    sane_slice,
    sec_to_nice_str,
    static_vars,
    time_from_color_str,
    time_to_nice_str,
    weighted_percentile,
)
from . import geo as geo
from .geo import angle, dist, find_maxima_prominence_isolation
