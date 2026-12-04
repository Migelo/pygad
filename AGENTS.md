# AGENTS.md

Guidance for AI agents (and humans) working in this repository. Everything here was verified against the tree on 2026-07-16; build/packaging/lint sections re-verified 2026-12-03.

## What this is

**PyGAD** — a Python + small C++/ctextension framework for analyzing Gadget/Gizmo/Arepo SPH simulation snapshots (cosmology, gas physics, absorption spectra, plotting). ~25k LOC. Dist package name is **`pygadmpa`**; you import it as **`pygad`**. Upstream: github.com/Migelo/pygad (formerly bitbucket.org/broett/pygad).

This is **not** the genetic-algorithm `pygad` package — do not confuse the two.

## Hard environment constraints

- **Python 3.11–3.14.** `pyproject.toml` has `requires-python = ">=3.11"`; the CI matrix and classifiers are 3.11–3.14. End-of-life Python versions are dropped rather than supported (3.10 went EOL in Oct 2026). The local `.venv` uses 3.12.
- **Build system:** `pyproject.toml` (`[project]` metadata, PEP 621) + **scikit-build-core** driving **`CMakeLists.txt`**, which builds `pygad/C/cpygad.so` and installs the `bin/` scripts. Version comes from git tags via **setuptools-scm** (there is no versioneer and no `setup.py`/`setup.cfg`/`MANIFEST.in`). `pip` fetches CMake/Ninja itself if the system has none.
- **System libs required to build the C library:** GSL (`libgsl-dev` / `brew install gsl`), a C++11 compiler with OpenMP (`g++`). Found by CMake's `FindGSL`/`FindOpenMP`; non-standard prefixes via `GSL_ROOT_DIR` (or legacy `GSL_HOME`) / `OpenMP_ROOT`.
- **macOS extra:** Apple clang ships no OpenMP runtime: `brew install libomp`. `CMakeLists.txt` points `FindOpenMP` at `$(brew --prefix)/opt/libomp` automatically; CI builds a wheel on `macos-latest` to keep this working.

## Setup (verified working recipe)

```bash
# 1. venv on a supported Python (uv is available in this env)
uv venv --python 3.12 .venv

# 2. install deps + build the C library (scikit-build-core runs CMake and
#    installs cpygad.so into site-packages; pygad/C/__init__.py finds it there
#    even when `pygad` is imported from the source tree)
VIRTUAL_ENV="$PWD/.venv" uv pip install -e ".[dev]"
.venv/bin/pre-commit install   # optional: lint on commit

# 3. smoke check (the first import downloads the auxiliary data — see below; PYGAD_SKIP_DATA_BOOTSTRAP=1 skips that)
.venv/bin/python -c "import pygad; print(pygad.__version__)"
```

The canonical scripted setup is `.devcontainer/setup.sh` (used by the devcontainer `postCreateCommand`); it does `apt-get install libgsl-dev g++ gcc build-essential clang-format`, then `python -m venv .venv && pip install -e . && pip install ipython ipykernel jupyter`.

### Known setup landmines
- **The editable install does not rebuild C++ automatically.** After changing anything under `pygad/C/`, re-run `uv pip install -e .`. For a quick source-tree build without pip: `cmake -S . -B build/dev && cmake --build build/dev` (puts `cpygad.so` into `pygad/C/`; an editable install's own build still takes precedence).
- **The first `import pygad` downloads ~860 MB** (~2.2 GB extracted; see next section) if the data are missing. Without a terminal (agents, scripts, CI) it does so without asking; set `PYGAD_SKIP_DATA_BOOTSTRAP=1` to only import.

## Auxiliary data (fetched on first import)

`pygad/auxdata.py` downloads + extracts four tarballs into `pygad/`. `fetch_on_first_import()`, the last line of `pygad/__init__.py`, lists what is missing and fetches it with a progress bar; in a terminal it asks first. It runs once per installation: the file `pygad/.data-bootstrapped`, created atomically, marks that it did, so of many processes importing at once only one downloads, and an offline machine is not delayed on every import. Declining or a failed download does not break the import. Data still missing after that is fetched when it is needed — `auxdata.ensure_for(path)` is called where the data is read (`Snapshot`/`gadget.FileReader` for `snaps/`, `Wiersma_CoolingTable`, `IonisationTable`, `ssp.load_table`). `pygad.auxdata.fetch()` gets all of them (or `fetch('snaps')` one), as `runTestsAll.py`, `tests/test_correctness_core.py` (which opens a snapshot file directly) and the CI action do. Extraction goes into a temporary directory inside `pygad/` that is then renamed into place, so an interrupted download never leaves a half-filled data set behind that would count as present. The ion blocks (`HI`, `OVI`, …) are defined from the `ions` list in `config/derived.cfg` while the tables are not there yet (keep that list in sync with the tables).

| Archive | Extracts to | Purpose |
|---|---|---|
| `z_0.000_highres.tar.gz` | `pygad/CoolingTables/` | cooling-function tables |
| `iontbls.tar.gz` | `pygad/iontbls/` | ionisation tables |
| `snaps.tar.gz` | `pygad/snaps/` | test snapshots (~388 MB) |
| `bc03.tar.gz` | `pygad/bc03/` | Bruzual & Charlot 2003 SSP model |

- **Base URL** defaults to `https://github.com/Migelo/pygad/releases/download/pygad-data`. Override with env var **`PYGAD_DATA_BASE_URL`**.
- **`PYGAD_SKIP_DATA_BOOTSTRAP=1`** skips the download on first import and the devcontainer script's (`.devcontainer/setup.sh`); pygad then fetches each data set when it is needed.
- CI caches the four extracted directories (`.github/actions/setup-pygad`) and runs `pygad.auxdata.fetch()` on a cache miss. The macOS job only builds the wheel and imports pygad with `PYGAD_SKIP_DATA_BOOTSTRAP=1`.

## Verification gates

| Gate | Command | What it checks | Notes |
|---|---|---|---|
| **Doctest suite (primary)** | `.venv/bin/python runTestsAll.py` | doctests across every submodule | Takes a few minutes. **Exit code = number of failed doctests** (0 = pass). Fetches missing auxiliary data first; needs the C extension. |
| **Regression tests** | `.venv/bin/python tests/test_bugfixes.py` | 3 historical bug fixes (units div, derive cache, cfg undefine) | Fast (~1 s). No auxiliary data needed beyond import. |
| **Plotting smoke** | `cp tests/QuickStart.py . && .venv/bin/python QuickStart.py` | end-to-end plotting pipeline | Needs a non-interactive backend; heavy. |
| **Lint** | `.venv/bin/pre-commit run --all-files` (or `ruff check .`) | ruff `E9,E722,F,B,UP,W605` + TOML/YAML checks | **CI gate** (`lint` job). Config in `pyproject.toml` `[tool.ruff]`; F403/F405 (star imports) are ignored, plus a shrinking list of pre-existing findings that later modernisation steps remove — never add to that list. Also enforces LF line endings (`mixed-line-ending`; `.gitattributes` has `* text=auto eol=lf`). |
| **Type check** | `.venv/bin/mypy` | the annotated modules listed in `pyproject.toml` `[tool.mypy] files` | **CI gate** (`typecheck` job). Other modules are analysed for their types but not reported (`follow_imports = "silent"`). |
| **Import health** | `.venv/bin/python -c "import pygad"` | bootstrap + data + C ext load | The devcontainer script's final check. |

### Doctest infra caveat (important)
Tests are **doctests**, run through a **custom numeric checker** in `pygad/doctest/doctest.py` (`NumericOutputChecker`). It **normalizes away** array `shape=(...)` metadata and numpy scalar wrappers (`np.float64`, `np.True_`, `np.void`) before comparison, compares floats with `rel_tol=5e-6`/`abs_tol=1e-12`, and requires the rest of the text to match with whitespace ignored (so units such as `units="km s**-1"` count). Until 2026-12 it compared only the numbers — the units in expected outputs older than that were never checked. An expected output containing `...` (ELLIPSIS) still only has its numbers compared. Consequence: doctests will **not** catch shape regressions or dtype changes (e.g. `float32` vs `float64`). `DOCTEST_FAILURES.md` (deleted in 07fdac9; read it with `git show 07fdac9^:DOCTEST_FAILURES.md`) has the history of why each normalization was added. When you add doctests, be aware they are lenient on shape/type.

## Repo layout

```
pygad/
  __init__.py          package bootstrap: gc tuning, submodule imports, lazy `plotting` (module __getattr__)
  auxdata.py           download/extraction of the auxiliary data (see above)
  environment.py       verbosity levels, gc_full_collect, module_dir
  tools.py             large misc collection (traced-gas readers, zoom prep, info files) ~49KB
  mem_debug.py         memory-tracking helpers
  units/               Unit / UnitArr / UnitQty / UnitScalar — the unit system (units.py parser, unit_arr.py array subclass)
  utils/               utils.py, safe_eval.py (sandboxed AST evaluator), geo.py, term.py
  snapshot/            THE CORE: snapshot.py (~75KB) + snapshotcache.py (~95KB), derived.py, derive_rules.py, masks.py, sim_arr.py
  gadget/              binary+HDF5 IO: lowlevel_file.py (~37KB format 1/2/3 parsing), handler.py, config.py
  config/              *.cfg — gadget.cfg (block names), units.cfg (~152 units), derived.cfg (derived-quantity rules)
  binning/             SPH binning: core.py, cbinning.py (C-backed), mapping.py, oneDbinning.py
  octree/              octree.py (pure py) + coctree.py (C-backed via ctypes)
  kernels/             SPH kernel definitions.py + integral.py; uses pygad/C/cpygad.so
  C/                   C++ extension (src/, include/) → cpygad.so; kernels + Voigt + octree; loaded via ctypes in C/__init__.py
  physics/             cosmology.py, cooling.py, quantities.py
  ssp/                 bc_ssp.py — Bruzual & Charlot stellar populations
  transformation/      rotation/translation matrices
  cloudy/              treecol.py (HEALPix tree column density), cloudy_tables.py
  analysis/            absorption_spectra.py (~84KB, largest file), fit_profiles.py (~60KB Voigt fitting), halo.py, properties.py, sph_eval.py, vpfit.py
  plotting/            maps.py, general.py, profiles.py, colormaps.py (matplotlib; imported on first use — see below)
  doctest/             the custom doctest runner + numeric checker
  cmdtool/             gCache.py — snapshot caching CLI backend
  tracing/             gtracepy3, gtracegaspy3 — gas-tracing pipeline scripts
commands/              CmdCatalog.py, CmdStarform.py, CmdTraceGas.py
bin/                   ginsp, gconv, gCache3, gCatalog3, gStarform3 — installed console scripts
tests/                 pytest regression tests (test_critical_*.py, test_bugfixes.py), QuickStart.py
runTestsAll.py         doctest runner entry point
pyproject.toml         metadata, deps, scikit-build-core / setuptools-scm / ruff config
CMakeLists.txt         builds cpygad.so (GSL + OpenMP), installs bin/ scripts
```

## Conventions

- **Star imports are being replaced by explicit ones, leaf packages first.** `units/`, `utils/` and `C/` import explicitly and define `__all__` (which is what `from pygad.units import *` elsewhere now exports); the rest (`snapshot/`, `analysis/`, `tools.py`, …) still uses `from ... import *` (ruff ignores F403/F405 for that). Names are exported at package level — `import pygad` exposes `Snapshot`, `UnitArr`, etc. directly. Unused imports (F401) are a lint error: mark a re-export with a redundant alias, `from . import x as x` / `from .m import f as f`, or list it in `__all__`. When you convert a package, list its public names in `__all__`; ruff then reports the names its users got through the star import (F405 → F821), some of which are real bugs.
- **`pg.units` is the `pygad.units` package** (it used to be the `units.py` module, shadowed by a star import without `__all__`, so the `unit_arr` doctests never ran). **`pg.snapshot` is still the `snapshot.py` module** for the same reason — fix it when `snapshot/` gets explicit imports.
- **Submodule import order matters.** `pygad/__init__.py` imports submodules in a specific sequence (utils → environment → auxdata → tools → snapshot → transformation → units → cloudy → analysis → binning → ssp → octree → gadget → kernels → physics; `plotting` on first use) to avoid circular imports. A new submodule that depends on another must be imported after its dependency. The docstring in `__init__.py` documents this contract.
- **The unit system is load-bearing.** `UnitArr`/`UnitQty`/`UnitScalar` are `ndarray` subclasses that carry `.units`. Arithmetic propagates units; many bugs in this codebase come from silently dropping units or comparing unitful to unitless. Preserve units in new code.
- **Particle types** are indexed 0–5 (gas, dm, …). Derived quantities come from rules in `config/derived.cfg` + `snapshot/derive_rules.py`; `_host_derive_block` computes/caches them (note the `cache=True` parameter — see `tests/test_bugfixes.py` fix 1).
- **C extension via ctypes**, not a CPython extension module. `pygad/C/__init__.py` does `cdll.LoadLibrary` on `cpygad*.so` and sets `argtypes`/`restype` by hand. If you change a C signature in `pygad/C/src/`, you **must** update the ctypes declarations in `C/__init__.py`, `binning/cbinning.py`, and `octree/coctree.py`. The library is built by `CMakeLists.txt` and always named `cpygad.so` (no `lib` prefix, no ABI tag, also on macOS — intentional, for `dlopen`); wheels are tagged `py3-none-<platform>` since the library does not depend on the Python ABI.
- **Plotting** (`pygad/plotting`) is imported on first access to `pygad.plotting` (a module `__getattr__` in `pygad/__init__.py`), or with `import pygad.plotting`: `import pygad` loads no matplotlib (`tests/test_lazy_imports.py`). Import matplotlib inside functions in modules outside `plotting/` (see `analysis/vpfit.py:plot_fit`).
- **`UnitArr` units belong to the array object.** `convert_to` on a view converts the whole base array in place, so it relabels every `UnitArr` up the base chain (a `SimArr` block of a family sub-snapshot converts the root block). `float()`/`int()` of one-element arrays and `np.ptp` are handled explicitly (NumPy 2 no longer does). See `tests/test_unitarr_regressions.py`.
- **String formatting:** f-strings (the `%` operator is gone; ruff UP031 enforces it). `format(q, '')` / `f'{q}'` of a `UnitArr` equals `str(q)` and keeps the units; a numeric spec (`f'{q:.2f}'`) formats the bare number of a 0-d array, as `'%.2f' % q` did. Beware `{x}` of a bare `np.float32` prints more digits than `str(x)`, and `%d` → `{int(x)}` when `x` may be a float.
- **Paths:** use `pathlib.Path(...).expanduser()` for user-supplied paths (and read the expanded path, not the original string). `environment.module_dir` stays a `str` ending in `/` because doctests and user code concatenate it.
- **Diagnostics go through logging.** Library code reports progress with `environment.log(environment.VERBOSE_X, *values, end=...)` (print()'s arguments) behind the usual `if verbose >= environment.VERBOSE_X:` guard. The guard (global `environment.verbose` or a function's `verbose=` argument) decides what is emitted. `log` sends it to the `pygad` logger (`environment.logger`) with a standard level (`LOG_LEVELS`: TACITURN/NORMAL → INFO, TALKY → DEBUG). Its default handler writes to the *current* `sys.stdout` like print() did, so doctests see it, and a handler or `logger.setLevel` can redirect or silence it. Warnings printed to stderr and the CLI tools' (`cmdtool/`, `tracing/`, `bin/`) output are still print()s.
- **Type hints:** the public API of the modules in `[tool.mypy] files` (`units/`, `environment.py`, `auxdata.py`, `snapshot/snapshot.py`'s `Snapshot`) is annotated; keep new public functions there annotated. `units.units` defines the aliases `UnitLike` (what `Unit()` accepts) and `Subs` (substitutions or a snapshot). The `UnitArr` overrides of `ndarray` methods (operators, reductions, `astype`, …) are left unannotated: numpy's stubs type them with many overloads that a subclass would have to match.
- **Doctests are the test suite.** Most functions carry `>>>` examples; the numeric checker makes them tolerant. When changing a function's numeric output, update its doctest expected values and re-run `runTestsAll.py`.

## Known issues & where to look

- **`DOCTEST_FAILURES.md`** (removed from the tree; `git show 07fdac9^:DOCTEST_FAILURES.md`) — 19 historical failures and their fixes (NumPy-2 `.ptp`, Py3.12 `collections.Iterable`, SciPy 1.14 `interp2d`→`RegularGridInterpolator`, a 15.7 TiB allocation in `flow_rates`, etc.). Read before touching numerics.
- **`TODO.md`** — acknowledged, intentionally-open limitations (EAGLE block names, `__array_wrap__` vs `__numpy_ufunc__`, halo-finder interface). Don't "fix" these without discussion.
- **`review/REVIEW.md`** (removed from the tree in 98aba84; `git show 98aba84^:review/REVIEW.md`, per-slice files likewise) — a full code review (136 findings: 13 CRITICAL / 29 HIGH / 54 MEDIUM / 40 LOW) with file:line locations and suggested fixes, plus per-slice `review/01-…09-…`. All CRITICAL findings (#118) and the HIGH ones (modernisation step 3, with regression tests in `tests/test_critical_*.py` / `tests/test_correctness_*.py`) are fixed, except: the hard-coded SIMBA particle-count detection in `gadget/lowlevel_file.py` and the EAGLE `Z`/`elements` mapping (TODO.md) — both need a design decision; `_correct_virial_info` in `snapshotcache.py` stays disabled. MEDIUM/LOW findings are still worth reading before editing a file. (Stale findings: `.ptp()` in `binning/core.py` is `UnitArr.ptp`, fine on NumPy 2; `correlation_chart` already restored `useoffset`.)
- **`pygad/analysis/fit_profiles.py`** is a port of the pygadfit scripts that the package does not import (`pg.analysis.find_regions`, `fit_profiles`, … are `vpfit.py`'s). Its `Spectrum` class needs pygadfit's `physics.py`/`utils.py` on `sys.path`; the fitting functions do not.

## Working in this repo — quick rules

1. **Always use the `.venv` (Python 3.12).** Never the system Python.
2. After any source change to `pygad/`, re-run `.venv/bin/python runTestsAll.py` and `.venv/bin/python tests/test_bugfixes.py`. A change to a C signature requires a rebuild (`pip install -e .` again).
3. Do not add `print()` diagnostics to library code — use `environment.log` (see Conventions).
4. Prefer specific `except SomeError:` over bare `except:` / `except Exception:` — bare-except swallowing is the single biggest debuggability problem here.
5. When you see `==` where an assignment is intended, or `not a==b and c==d` without parentheses, treat it as a bug, not style.
6. The `reviewer` agent specialist is **unavailable in this environment** (404s); use the general-purpose `task` agent for review/research work.
