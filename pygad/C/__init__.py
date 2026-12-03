"""
Basic loading of the fast C library.

``cpygad.so`` is a plain shared library (built by CMakeLists.txt) that is
loaded through ctypes. It is looked up as if it were the submodule
``pygad.C.cpygad``: that finds it next to this file (regular installs and
in-tree developer builds) as well as in scikit-build-core editable installs,
whose import hook maps the module name to the build output.
"""
__all__ = ['cpygad',
           # ctypes, re-exported for the modules declaring the C signatures
           'POINTER', 'byref', 'c_char_p', 'c_double', 'c_int', 'c_size_t',
           'c_uint', 'c_void_p', 'create_string_buffer']

import importlib.util
import os
import sys
from ctypes import (POINTER, byref, c_char_p, c_double, c_int, c_size_t,
                    c_uint, c_void_p, cdll, create_string_buffer)

from .. import environment


def _find_cpygad():
    try:
        spec = importlib.util.find_spec(__name__ + ".cpygad")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.origin and os.path.isfile(spec.origin):
        return spec.origin
    candidate = os.path.join(os.path.dirname(__file__), "cpygad.so")
    if os.path.isfile(candidate):
        return candidate
    raise ImportError(
        "pygad's C library cpygad.so was not found. Build it by installing "
        "pygad (`pip install .` or `pip install -e .`), or for a source-tree "
        "build run `cmake -S . -B build/dev && cmake --build build/dev`."
    )


cpygad_path = _find_cpygad()
cpygad = cdll.LoadLibrary(cpygad_path)
if environment.verbose >= environment.VERBOSE_TALKY:
    print(f"cpygad found at {cpygad_path}", file=sys.stderr)

cpygad.cubic.restype = c_double
cpygad.cubic.argtypes = [c_double, c_double]
cpygad.quartic.restype = c_double
cpygad.quartic.argtypes = [c_double, c_double]
cpygad.quintic.restype = c_double
cpygad.quintic.argtypes = [c_double, c_double]
cpygad.Wendland_C2.restype = c_double
cpygad.Wendland_C2.argtypes = [c_double, c_double]
cpygad.Wendland_C4.restype = c_double
cpygad.Wendland_C4.argtypes = [c_double, c_double]
cpygad.Wendland_C6.restype = c_double
cpygad.Wendland_C6.argtypes = [c_double, c_double]

cpygad.Voigt.restype = c_double
cpygad.Voigt.argtypes = [c_double, c_double, c_double]
