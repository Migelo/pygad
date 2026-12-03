'''
Auxiliary data: cooling and ionisation tables, the Bruzual & Charlot (2003) SSP
models and the test snapshots.

The data are not part of the package. Each data set is downloaded from the
``pygad-data`` release on GitHub (or from ``$PYGAD_DATA_BASE_URL``) and
extracted into the package directory the first time it is needed, e.g. when a
snapshot in ``module_dir + 'snaps/'`` is opened or the cooling tables are read.
To get them up front -- e.g. before working offline:

    >>> import pygad
    >>> pygad.auxdata.fetch()               # doctest: +SKIP
    >>> pygad.auxdata.fetch('snaps')        # doctest: +SKIP

Doctests:
    >>> sorted(DATASETS)
    ['CoolingTables', 'bc03', 'iontbls', 'snaps']
    >>> is_available('snaps')
    True
    >>> provides(module_dir + 'iontbls/tbls-i45'), provides('/elsewhere/snap')
    ('iontbls', None)
    >>> ensure_for('/somewhere/else/snapshot_042')  # not pygad's data: no-op
'''
__all__ = ['DATASETS', 'fetch', 'is_available', 'provides', 'ensure_for']

import os
import sys
import time
from pathlib import Path
from typing import Union

from .environment import module_dir

StrPath = Union[str, 'os.PathLike[str]']

#: name -> (release archive, path whose existence means "available"), both
#: relative to the package directory, which is also where they are extracted
DATASETS: dict[str, tuple[str, str]] = {
    'CoolingTables': ('z_0.000_highres.tar.gz', 'CoolingTables/z_0.000.hdf5'),
    'iontbls': ('iontbls.tar.gz', 'iontbls'),
    'bc03': ('bc03.tar.gz', 'bc03'),
    'snaps': ('snaps.tar.gz', 'snaps'),
}

_DEFAULT_BASE_URL = 'https://github.com/Migelo/pygad/releases/download/pygad-data'


def _data_root() -> Path:
    return Path(module_dir)


def is_available(name: str) -> bool:
    '''Whether the data set `name` (a key of `DATASETS`) is present.'''
    return (_data_root() / DATASETS[name][1]).exists()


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
            _download_and_extract(DATASETS[name][0])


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
    for name, (_archive, marker) in DATASETS.items():
        if rel.parts[:1] == Path(marker).parts[:1]:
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
    for unit in ['B', 'KB', 'MB', 'GB']:
        if nbytes < 1024 or unit == 'GB':
            return f'{nbytes:.1f} {unit}'
        nbytes /= 1024.0
    return f'{nbytes:.1f} GB'


def _download_with_progress(url: str, archive_path: Path,
                            data_file: str) -> None:
    import urllib.request

    req = urllib.request.Request(url, headers={'User-Agent': 'pygad'})
    with urllib.request.urlopen(req, timeout=120) as response, \
            open(archive_path, 'wb') as out:
        total_hdr = response.headers.get('Content-Length')
        total = int(total_hdr) if total_hdr and total_hdr.isdigit() else None

        downloaded = 0
        last_pct = -5
        last_time = 0.0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            now = time.time()

            if total:
                pct = int(downloaded * 100 / total)
                if pct >= last_pct + 5 or now - last_time >= 1.5:
                    print(f'pygad: downloading {data_file}: {pct:3d}% '
                          f'({_human_size(downloaded)}/{_human_size(total)})',
                          file=sys.stderr, flush=True)
                    last_pct = pct
                    last_time = now
            elif now - last_time >= 1.5:
                print(f'pygad: downloading {data_file}: {_human_size(downloaded)}',
                      file=sys.stderr, flush=True)
                last_time = now


def _merge_into(src: Path, dest: Path) -> None:
    '''Move `src` to `dest`; if both are directories, move what dest lacks.'''
    if not dest.exists():
        os.replace(src, dest)       # atomic: no half-extracted data set
    elif src.is_dir() and dest.is_dir():
        for child in src.iterdir():
            _merge_into(child, dest / child.name)
    # else: keep what is there (e.g. fetched concurrently by another process)


def _download_and_extract(data_file: str) -> None:
    # (imported here: only needed once, and they slow down `import pygad`)
    import http.client
    import shutil
    import tarfile
    import tempfile

    base_url = os.getenv('PYGAD_DATA_BASE_URL', _DEFAULT_BASE_URL).rstrip('/')
    url = f'{base_url}/{data_file}'
    print(f'pygad: downloading {data_file} from {url} (needed once)',
          file=sys.stderr, flush=True)

    root = _data_root()
    with tempfile.NamedTemporaryFile(suffix='.tar.gz', delete=False) as tmp:
        archive_path = Path(tmp.name)
    try:
        last_err = None
        for attempt in range(1, 4):
            try:
                _download_with_progress(url, archive_path, data_file)
                break
            except (OSError, http.client.HTTPException) as err:
                last_err = err
                if attempt < 3:
                    print(f'pygad: retry {attempt}/2 for {data_file} after '
                          f'error: {err}', file=sys.stderr, flush=True)
                    time.sleep(2)
        else:
            raise RuntimeError(f'failed to download {url}: {last_err}')

        print(f'pygad: extracting {data_file} ...', file=sys.stderr, flush=True)
        # extract next to the final location (same file system), then move
        # into place, so that an interrupted extraction leaves nothing behind
        # that would count as available
        staging = Path(tempfile.mkdtemp(prefix='.extract-', dir=root))
        try:
            with tarfile.open(archive_path, mode='r:gz') as archive:
                # 'data' filter: refuse absolute paths, links out of the
                # target, device files, ... (and the Python 3.14 default)
                archive.extractall(staging, filter='data')
            for item in staging.iterdir():
                _merge_into(item, root / item.name)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        print(f'pygad: extracted {data_file}', file=sys.stderr, flush=True)
    finally:
        archive_path.unlink(missing_ok=True)
