"""Content fingerprints for reproducible experiment provenance."""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional, Union


@lru_cache(maxsize=512)
def _file_content_sha256(path: str, size: int, mtime_ns: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_files(paths: Iterable[Union[str, Path]]) -> str:
    """Return a stable hash of resolved file paths and their full contents."""
    digest = hashlib.sha256()
    for path in sorted(Path(item).expanduser().resolve() for item in paths):
        digest.update(path.as_posix().encode("utf-8", errors="surrogatepass"))
        digest.update(b"\0")
        try:
            stat = path.stat()
        except OSError:
            digest.update(b"MISSING\0")
            continue
        if not path.is_file():
            digest.update(b"NOT_A_FILE\0")
            continue
        digest.update(_file_content_sha256(str(path), stat.st_size, stat.st_mtime_ns).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def implementation_fingerprint(project_root: Optional[Union[str, Path]] = None) -> str:
    """Fingerprint the runner and all Python implementation modules."""
    root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parent.parent
    source_files = [root / "run_experiments.py", *sorted((root / "src").rglob("*.py"))]
    return fingerprint_files(source_files)
