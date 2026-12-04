'''
Module for the pygad snapshots.

These are structures for Gadget snapshots. The reading, though, is done by the
gadget module.
'''
from ..environment import module_dir
# not clear how to import: are used often e.g. ege_from_form
from .derive_rules import *
from .derived import read_derived_rules
from .masks import *
from .sim_arr import *
from .snapshot import *
from .snapshotcache import *

read_derived_rules(['./derived.cfg',
                   '~/.config/pygad/derived.cfg',
                   module_dir+'config/derived.cfg'])
