'''
Auxiliary data: cooling and ionisation tables, the Bruzual & Charlot (2003) SSP
models and the test snapshots.

The data are not part of the package. They are downloaded from the ``pygad-data``
release on GitHub (or from ``$PYGAD_DATA_BASE_URL``) and extracted into the
package directory on the first import of pygad, which asks before doing so if it
runs in a terminal (``PYGAD_SKIP_DATA_BOOTSTRAP=1`` skips this). Data sets that
are missing after that are fetched when they are needed, e.g. when a snapshot in
``module_dir + 'snaps/'`` is opened or the cooling tables are read.
To get them by hand:

    import pygad
    pygad.auxdata.fetch()           # all data sets
    pygad.auxdata.fetch('snaps')    # or just some

Doctests:
    >>> sorted(DATASETS)
    ['CoolingTables', 'bc03', 'iontbls', 'snaps']
    >>> is_available('snaps')
    True
    >>> provides(module_dir + 'iontbls/tbls-i45'), provides('/elsewhere/snap')
    ('iontbls', None)
    >>> ensure_for('/somewhere/else/snapshot_042')  # not pygad's data: no-op
'''
__all__ = ['DATASETS', 'fetch', 'fetch_on_first_import', 'is_available',
           'provides', 'ensure_for']

import io
import os
import sys
import time
from pathlib import Path
from typing import NamedTuple, Union

from .environment import module_dir

StrPath = Union[str, 'os.PathLike[str]']


class Dataset(NamedTuple):
    archive: str    # name of the release asset
    marker: str     # exists (in the package directory) if the data are present
    size: int       # of the archive in bytes
    content: str


DATASETS = {
    'CoolingTables': Dataset('z_0.000_highres.tar.gz', 'CoolingTables/z_0.000.hdf5',
                             2_778_986, 'cooling function tables'),
    'iontbls': Dataset('iontbls.tar.gz', 'iontbls',
                       310_838_670, 'ionisation tables'),
    'bc03': Dataset('bc03.tar.gz', 'bc03',
                    141_105_789, 'Bruzual & Charlot (2003) SSP models'),
    'snaps': Dataset('snaps.tar.gz', 'snaps',
                     407_502_090, 'test snapshots'),
}

_DEFAULT_BASE_URL = 'https://github.com/Migelo/pygad/releases/download/pygad-data'

#: created in the package directory by the first import that misses data
_FIRST_IMPORT_MARKER = '.data-bootstrapped'


def _data_root() -> Path:
    return Path(module_dir)


def is_available(name: str) -> bool:
    '''Whether the data set `name` (a key of `DATASETS`) is present.'''
    return (_data_root() / DATASETS[name].marker).exists()


def fetch(*names: str) -> None:
    '''
    Download and extract the given data sets, unless they are present already.

    Args:
        names (str):    Keys of `DATASETS`; all of them if none is given.
    '''
    for name in names or DATASETS:
        if name not in DATASETS:
            raise KeyError(f'Unknown data set "{name}"; known are: '
                           f'{", ".join(DATASETS)}')
        if not is_available(name):
            _download_and_extract(name)


def _say(*values: object, end: str = '\n') -> None:
    print(*values, end=end, file=sys.stderr, flush=True)


def _interactive() -> bool:
    return (sys.stdin is not None and sys.stdin.isatty()
            and sys.stderr.isatty())


def fetch_on_first_import() -> None:
    '''
    Fetch the missing data sets if this is the first import of this installation.

    `import pygad` calls this. In a terminal it asks first. If the user declines
    or the download fails, the import goes on, later imports do not try again,
    and the data sets are fetched when they are needed.
    '''
    missing = [name for name in DATASETS if not is_available(name)]
    if not missing or os.getenv('PYGAD_SKIP_DATA_BOOTSTRAP') == '1':
        return
    try:
        # atomic: if many processes import pygad at once (MPI), one downloads
        (_data_root() / _FIRST_IMPORT_MARKER).touch(exist_ok=False)
    except OSError:     # not the first import or a read-only installation
        return

    import tarfile
    import zlib

    later = ('pygad: missing data sets are downloaded when they are needed, or '
             'with pygad.auxdata.fetch()')
    total = sum(DATASETS[name].size for name in missing)
    _say('pygad: first import, some auxiliary data are missing:')
    for name in missing:
        _say(f'  {name:<14}{_human_size(DATASETS[name].size):>9}  '
             f'{DATASETS[name].content}')
    _say(f'pygad: {_human_size(total)} to download into {_data_root()}')
    interactive = _interactive()
    try:
        if interactive:
            _say('Download now? [Y/n] ', end='')
            if input().strip().lower() not in ('', 'y', 'yes'):
                _say(later)
                return
        fetch(*missing)
        _say('pygad: auxiliary data ready')
    except KeyboardInterrupt:
        if not interactive:
            raise
        _say('\npygad: cancelled')
        _say(later)
    except (RuntimeError, OSError, EOFError, tarfile.TarError, zlib.error) as err:
        _say(f'pygad: could not get the data: {err}')
        _say(later)


def provides(path: StrPath) -> str | None:
    '''
    The name of the data set that `path` belongs to (whether it is present or
    not), or None if it is not in one of pygad's data directories.
    '''
    try:
        rel = Path(path).expanduser().resolve().relative_to(
                _data_root().resolve())
    except ValueError:
        return None
    for name, dataset in DATASETS.items():
        if rel.parts[:1] == Path(dataset.marker).parts[:1]:
            return name
    return None


def ensure_for(path: StrPath) -> None:
    '''
    Fetch the data set that `path` belongs to if `path` does not exist.

    Paths outside of pygad's data directories are ignored, as are paths of data
    sets that are present (but may lack the requested file).
    '''
    if Path(path).expanduser().exists():
        return
    name = provides(path)
    if name is not None:
        fetch(name)


def _human_size(nbytes: float) -> str:
    for unit in ['B', 'kB', 'MB']:
        if nbytes < 1000:
            return f'{nbytes:.1f} {unit}'
        nbytes /= 1000
    return f'{nbytes:.1f} GB'


class _Progress:
    '''
    Show the progress of a download or extraction on stderr: a bar that is redrawn
    in place in terminals and notebooks, a line per 10% elsewhere (log files).
    '''

    def __init__(self, label: str, total: int) -> None:
        self._label = label
        self._total = max(total, 1)
        self._done = 0
        self._bar = sys.stderr.isatty() or 'ipykernel' in sys.modules
        self._start = self._last_drawn = time.monotonic()
        self._last_decile = 0

    def __enter__(self) -> '_Progress':
        return self

    def __exit__(self, *exc: object) -> None:
        if self._bar:
            self._draw()
            _say()

    def _percent(self) -> int:
        return min(100, 100 * self._done // self._total)

    def update(self, done: int) -> None:
        self._done = done
        if self._bar:
            if time.monotonic() - self._last_drawn > 0.1:
                self._draw()
        elif self._percent() // 10 > self._last_decile:
            self._last_decile = self._percent() // 10
            _say(f'pygad:   {self._label} {self._percent():3d}% of '
                 f'{_human_size(self._total)}')

    def _draw(self) -> None:
        self._last_drawn = time.monotonic()
        speed = self._done / max(self._last_drawn - self._start, 1e-3)
        left = int(max(self._total - self._done, 0) / max(speed, 1.0))
        filled = self._percent() // 5
        line = (f'  {self._label} [{"#" * filled:.<20}] {self._percent():3d}%  '
                f'{_human_size(self._done)}  {_human_size(speed)}/s  '
                f'{left // 60}:{left % 60:02d} left')
        _say(f'\r{line:<79}', end='')


class _TrackedFile(io.FileIO):
    '''A file that reports to a `_Progress` how far it has been read.'''

    def __init__(self, path: Path, progress: _Progress) -> None:
        super().__init__(path)
        self._progress = progress

    def read(self, size: int | None = -1) -> bytes:
        data = super().read(size)
        self._progress.update(self.tell())
        return data


def _download(url: str, archive_path: Path, size: int) -> None:
    import urllib.request

    req = urllib.request.Request(url, headers={'User-Agent': 'pygad'})
    with urllib.request.urlopen(req, timeout=30) as response, \
            open(archive_path, 'wb') as out:
        # (GitHub and file:// tell the size; fall back to the expected one)
        size = int(response.headers.get('Content-Length') or size)
        with _Progress('downloading', size) as progress:
            while chunk := response.read(256 * 1024):
                out.write(chunk)
                progress.update(out.tell())


def _merge_into(src: Path, dest: Path) -> None:
    '''Move `src` to `dest`; if both are directories, move what dest lacks.'''
    if not dest.exists():
        os.replace(src, dest)       # atomic: no half-extracted data set
    elif src.is_dir() and dest.is_dir():
        for child in src.iterdir():
            _merge_into(child, dest / child.name)
    # else: keep what is there (e.g. fetched concurrently by another process)


def _download_and_extract(name: str) -> None:
    # (imported here: only needed once, and they slow down `import pygad`)
    import http.client
    import shutil
    import tarfile
    import tempfile

    data_file, _, size, _ = DATASETS[name]
    base_url = os.getenv('PYGAD_DATA_BASE_URL', _DEFAULT_BASE_URL).rstrip('/')
    url = f'{base_url}/{data_file}'
    _say(f'pygad: downloading {name} from {url} (needed once)')

    root = _data_root()
    with tempfile.NamedTemporaryFile(suffix='.tar.gz', delete=False) as tmp:
        archive_path = Path(tmp.name)
    try:
        last_err = None
        for attempt in range(1, 4):
            try:
                _download(url, archive_path, size)
                break
            except (OSError, http.client.HTTPException) as err:
                last_err = err
                if attempt < 3:
                    _say(f'pygad: retry {attempt}/2 for {data_file} after '
                         f'error: {err}')
                    time.sleep(2)
        else:
            raise RuntimeError(f'failed to download {url}: {last_err}')

        # extract next to the final location (same file system), then move
        # into place, so that an interrupted extraction leaves nothing behind
        # that would count as available
        staging = Path(tempfile.mkdtemp(prefix='.extract-', dir=root))
        try:
            with _Progress('extracting ', archive_path.stat().st_size) as progress, \
                    _TrackedFile(archive_path, progress) as file, \
                    tarfile.open(fileobj=file, mode='r:gz') as archive:
                # 'data' filter: refuse absolute paths, links out of the
                # target, device files, ... (and the Python 3.14 default)
                archive.extractall(staging, filter='data')
            for item in staging.iterdir():
                _merge_into(item, root / item.name)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    finally:
        archive_path.unlink(missing_ok=True)
