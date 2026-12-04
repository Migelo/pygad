'''
The pygad module is a light-weighted analysis module for Gadget files /
snapshots.

All sub-modules are imported along with a "import pygad" except the
plotting sub-module: it needs matplotlib, which is slow to import, and is loaded
on first use of `pygad.plotting` (or with `import pygad.plotting`).

doctests:
    >>> import pygad.doctest as doctest
    >>> import sys
    >>> print("ATTENTION: full doctest takes a few minutes!!!", file=sys.stderr)
    >>> print('testing module utils...', file=sys.stderr)
    >>> doctest.testmod(utils)
    TestResults(failed=0, attempted=5)
    >>> print('testing module auxdata...', file=sys.stderr)
    >>> doctest.testmod(auxdata)
    TestResults(failed=0, attempted=4)
    >>> print('testing module environment...', file=sys.stderr)
    >>> doctest.testmod(environment)
    TestResults(failed=0, attempted=4)
    >>> print('testing module units...', file=sys.stderr)
    >>> doctest.testmod(units)
    TestResults(failed=0, attempted=3)
    >>> print('testing module physics...', file=sys.stderr)
    >>> doctest.testmod(physics)
    TestResults(failed=0, attempted=4)
    >>> print('testing module kernels...', file=sys.stderr)
    >>> doctest.testmod(kernels)
    TestResults(failed=0, attempted=3)
    >>> print('testing module gadget...', file=sys.stderr)
    >>> doctest.testmod(gadget)
    TestResults(failed=0, attempted=3)
    >>> print('testing module transformation...', file=sys.stderr)
    >>> doctest.testmod(transformation)
    TestResults(failed=0, attempted=54)
    >>> print('testing module snapshot...', file=sys.stderr)
    >>> doctest.testmod(snapshot)
    TestResults(failed=0, attempted=118)
    >>> print('testing module octree...', file=sys.stderr)
    >>> doctest.testmod(octree)
    TestResults(failed=0, attempted=3)
    >>> print('testing module ssp...', file=sys.stderr)
    >>> doctest.testmod(ssp)
    TestResults(failed=0, attempted=2)
    >>> print('testing module binning...', file=sys.stderr)
    >>> doctest.testmod(binning)
    TestResults(failed=0, attempted=5)
    >>> print('testing module analysis...', file=sys.stderr)
    >>> doctest.testmod(analysis)
    TestResults(failed=0, attempted=6)

    #>>> print('testing module tools...', file=sys.stderr)
    #>>> doctest.testmod(.tools)
    #TestResults(failed=0, attempted=0)

    >>> print('testing module plotting...', file=sys.stderr)
    >>> from . import plotting
    >>> doctest.testmod(plotting)
    TestResults(failed=0, attempted=2)

For development:
    In order to make the include of pygad work:
    The submodules shall only depent globally on submodules that are listed
    previuously. That means, for instance, physics can depend on units but not
    vice versa. Global dependence on another module is when it is imported in the
    global namespace. Than implies, that including other modules within certain
    functions is allowed.
    Similar is required for the submodules.
'''
import gc

# isort: skip_file
# (`from . import x as x` marks the re-exports of the public API)
from . import utils as utils
from . import environment
from .environment import gc_full_collect
from .environment import module_dir as module_dir
from . import auxdata as auxdata
from .tools import prepare_zoom as prepare_zoom
from .tools import read_info_file as read_info_file
from .snapshot import *
from .transformation import *
from .units import *
from . import cloudy as cloudy
from . import analysis as analysis
from . import binning as binning
from . import ssp as ssp
from . import octree as octree
from . import gadget as gadget
from . import kernels as kernels
from . import physics as physics

# import all modules
# from . import units            made visible directly below
# from . import transformation   made visible directly below
# from . import snapshot         made visible directly below
# from . import tools            prepare zoom moved to SnapshotCache, others -> Cmd-scripts

# the version of this pygad
# this line gets changed by setup.py during installation, and hence is different
# for the repo and the installed module
#   - in the git repository:
#       simply calls `git_descr(module_dir, PEP440=True)`
#   - in the installed version
#       a string holding the value of above's function call at the moment of
#       installation via setup.py

# make some chosen elements directly visible
# from .units import Unit, Units, UnitArr, UnitQty, UnitScalar, Fraction
# from .physics import cosmology
# from .physics import G, m_p, solar
# from .transformation import Translation, Rotation
# from .snapshot import Snapshot, SubSnapshot, BallMask, BoxMask, DiscMask, IDMask, ExprMask, SimArr, SnapMask
# from .binning import gridbin2d, gridbin, smooth
# from .tools import prepare_zoom, read_info_file   # prepare_zoom moved to SnapshotCache, read_info_file to SnapshotProperty
# ################################################
# only import core objects to be visible on package level
# functions to be used from sub-modules only
# ################################################



def __getattr__(name):
    # the plotting sub-module is imported on first use (see the docstring)
    if name == 'plotting':
        import importlib

        return importlib.import_module('.plotting', __name__)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def __dir__():
    return sorted(set(globals()) | {'plotting'})


# default seems to be (700, 10, 10)
# pygad should more often collect garbage, since it has huge objects (SimArr and
# _Snaps), in critical cases, call `gc_full_collect`.
gc.set_threshold(50, 3, 3)
gc_full_collect()

try:
    # generated at build time by setuptools-scm (pyproject.toml)
    from ._version import version as __version__
except ImportError:
    # raw source tree without a build: fall back to the installed metadata
    from importlib.metadata import PackageNotFoundError, version

    try:
        __version__ = version("pygadmpa")
    except PackageNotFoundError:
        __version__ = "0+unknown"
    del version, PackageNotFoundError
if environment.verbose > environment.VERBOSE_QUIET:
    environment.log(environment.VERBOSE_TACITURN, 'imported pygad', __version__)

# last, so that the package is complete whatever happens to the download
auxdata.fetch_on_first_import()
