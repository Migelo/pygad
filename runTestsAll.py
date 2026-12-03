#!/usr/bin/env python3
"""
Created on Tue Apr 16 12:19:11 2019

@author: ubuntu1804
"""

import sys
import warnings

import pygad
from pygad.doctest import testmod

warnings.filterwarnings("ignore")
print("*********************************************************************")
print("pygad version ", pygad.__version__)
print("*********************************************************************")
pygad.environment.verbose = pygad.environment.VERBOSE_NORMAL
# the doctests use all auxiliary data sets: fetch missing ones up front
pygad.auxdata.fetch()
print("running pygad doctest...")

res = testmod(pygad)

print("*********************************************************************")
print("return code = ", res.failed)

sys.exit(res.failed)
