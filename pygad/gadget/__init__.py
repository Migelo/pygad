'''
Module for handling Gadget files.
'''
from ..environment import module_dir
from . import lowlevel_file as lowlevel_file
from .config import *
from .handler import *

read_config(['./gadget.cfg',
             '~/.config/pygad/gadget.cfg',
             module_dir+'config/gadget.cfg'])
