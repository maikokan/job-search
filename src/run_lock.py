"""Cross-process advisory lock for pipeline runs.

Only one process may write to a job-search SQLite database at a time.  Both the
daemon's scheduler and a manual CLI run (including the child spawned by the web
UI's ``POST /run``) acquire a non-blocking ``flock`` on a lock file next to the
database before opening the pipeline.  If the lock is busy the caller skips the
slot / refuses to start instead of opening a second writer on the same file.

The lock file path is derived from the DB path: ``<db_dir>/job-search.run.lock``
(override with ``JOB_SEARCH_RUN_LOCK``).  The file is left in place; only the
kernel-held advisory lock matters, so unlinking is avoided (it would create an
inode race with another waiter).
"""
from __future__ import annotations

import errno
import fcntl
import os
from pathlib import Path

LOCK_FILENAME = "job-search.run.lock"


class RunLock:
    """Held advisory lock handle.  Use :func:`acquire_run_lock` to obtain one."""

    def __init__(self, path: Path, fd: int) -> None:
        self.path = path
        self._fd: int | None = fd

    @property
    def held(self) -> bool:
        return self._fd is not None

    def release(self) -> None:
        """Release the lock and close the file descriptor (idempotent)."""
        fd = self._fd
        if fd is None:
            return
        self._fd = None
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    close = release

    def __enter__(self) -> RunLock:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


def run_lock_path(db_path: str | os.PathLike[str]) -> Path:
    """Return the lock file path guarding writes to ``db_path``.

    Defaults to ``<db_dir>/job-search.run.lock``.  Set ``JOB_SEARCH_RUN_LOCK``
    to put the lock somewhere else explicitly.
    """
    override = os.environ.get("JOB_SEARCH_RUN_LOCK")
    if override:
        return Path(override).expanduser()
    return Path(db_path).expanduser().parent / LOCK_FILENAME


def acquire_run_lock(path: str | os.PathLike[str]) -> RunLock | None:
    """Try to take an exclusive non-blocking advisory lock on ``path``.

    Returns a :class:`RunLock` handle when acquired, or ``None`` when another
    process/description already holds it.  Parent directories are created.
    """
    lock_path = Path(path).expanduser()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        if exc.errno in (errno.EACCES, errno.EAGAIN):
            return None
        raise
    # Best-effort pid stamp for operators inspecting the lock file.
    try:
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode())
    except OSError:
        pass
    return RunLock(lock_path, fd)


def is_run_locked(path: str | os.PathLike[str]) -> bool:
    """Return True iff another open description currently holds the lock."""
    lock_path = Path(path).expanduser()
    if not lock_path.exists():
        return False
    try:
        fd = os.open(str(lock_path), os.O_RDWR)
    except FileNotFoundError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                return True
            raise
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
    finally:
        os.close(fd)
