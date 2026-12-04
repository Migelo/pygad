# pygad README
[![CI](https://github.com/Migelo/pygad/actions/workflows/ci.yml/badge.svg)](https://github.com/Migelo/pygad/actions/workflows/ci.yml)

This module is a light-weighted (despite having ~25.000 lines of code and documentation) but comprehensive Python module that serves as a framework and basis for analysis of Gadget snapshots.

It supports all Gadget formats and is inspired and influenced by [pynbody].
[pygad] can read in Rockstar output, plot maps of any quantity, generate mock
absorption spectra, and much more.
However, its main power is its framework to conveniently analyse gadget snapshots
without the need to worry about format, read-in, indexing of blocks, units, etc.

---

## Citing pygad

If you use this code, please cite

```
Röttgers, B., Lyman alpha absorption beyond the disc of simulated spiral galaxies, Monthly Notices of the Royal Astronomical Society, vol. 496, no. 1, pp. 152â€“168, 2020. doi:10.1093/mnras/staa1490. 
https://arxiv.org/abs/2005.08580
```

BibTeX for convenience:
```
@ARTICLE{2020MNRAS.496..152R,
       author = {{R{\"o}ttgers}, Bernhard and {Naab}, Thorsten and {Cernetic}, Miha and {Dav{\'e}}, Romeel and {Kauffmann}, Guinevere and {Borthakur}, Sanchayeeta and {Foidl}, Horst},
        title = "{Lyman {\ensuremath{\alpha}} absorption beyond the disc of simulated spiral galaxies}",
      journal = {\mnras},
     keywords = {line: profiles, Galaxy: formation, quasars: absorption lines, Circumstellar matter, Astrophysics - Astrophysics of Galaxies},
         year = 2020,
        month = jul,
       volume = {496},
       number = {1},
        pages = {152-168},
          doi = {10.1093/mnras/staa1490},
archivePrefix = {arXiv},
       eprint = {2005.08580},
 primaryClass = {astro-ph.GA},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2020MNRAS.496..152R},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}

```

---

## Getting started

### Prerequisites

Written entirely in `Python` and `C++` (the latter only for speed relevant parts), it requires Python 3.11 or newer and the following additional quasi-standard modules (installed automatically by `pip`):

* `numpy`
* `matplotlib`
* `astropy`
* `scipy`
* `h5py` (only required if reading/writing format 3 snapshots)

as well as the free library

* [`GSL`][GSL]

and a C++11 compiler with OpenMP support. The C++ part is built with CMake
through [scikit-build-core](https://scikit-build-core.readthedocs.io) (`pip`
fetches both automatically). On Debian/Ubuntu: `apt install libgsl-dev g++`;
on macOS: `brew install gsl libomp`.



### Get and Install pygad

Clone and install the git repository:

```bash
$ git clone https://github.com/Migelo/pygad.git
$ cd pygad
$ pip install .
```
For full functionality, pygad needs the tables for the [Bruzual & Charlot (2003)][BC03] SSP model and ionisation Cloudy tables (here for [Haardt & Madau, 2001][HM01]) as well as some test snapshots and cooling function tables.
They are published as assets of this repository's `pygad-data` release and downloaded into the package directory (~860 MB, ~2.2 GB extracted) the first time you import pygad.
In a terminal, pygad asks first; scripts and notebooks download right away.
If you decline (or set `PYGAD_SKIP_DATA_BOOTSTRAP=1`), or if the download fails, each data set is downloaded when it is first needed.
To get them by hand, e.g. before working offline:

```python
import pygad
pygad.auxdata.fetch()          # or e.g. pygad.auxdata.fetch('snaps')
```

Set `PYGAD_DATA_BASE_URL` to download them from somewhere else.

### Configure

You probably need to customise [pygad]'s config files for your specific type of snapshots (even HDF5 block names can differ!).
The default config files live in `pygad/config/`; copy them to `~/.config/pygad/` and adjust them there (see `pygad/config/README.txt` and the comments inside the files).

### Use pygad

For a starter you could try something like the following in iPython:

```python
import matplotlib.pyplot as plt
import pygad
import pygad.plotting   # loaded on first use of pygad.plotting anyway
s = pygad.Snapshot('path/to/snap')
snap, halo = pygad.tools.prepare_zoom(s)
R200, M200 = pygad.analysis.virial_info(snap)
fig, ax, cbar = pygad.plotting.image(snap.gas, extent='5 Mpc')
ax.add_artist(plot.Circle([0,0], R200, facecolor='none', edgecolor='w'))
```

There is a Jupyter Notebook called `QuickStart.ipynb` in the root of this repo that shows some more of the features.

The showcase notebook can be started with

```
jupyter notebook QuickStart.ipynb
```

---

## Support, Contact

If you have any problems, ideas, found bugs, or want to contribute in some way, please
contact any of the current maintainers:

[cernetic@mpa-garching.mpg.de](mailto:cernetic@mpa-garching.mpg.de)

[jtan@mpa-garching.mpg.de](mailto:jtan@mpa-garching.mpg.de)



[pygad]: https://github.com/Migelo/pygad
[pynbody]: https://pynbody.github.io
[HM01]: https://ui.adsabs.harvard.edu/#abs/2001cghr.confE..64H/abstract
[BC03]: http://www.bruzual.org
[GSL]: http://www.gnu.org/software/gsl/
