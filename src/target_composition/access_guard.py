"""Runtime enforcement that training and validation never open test artifacts.

`ArtifactAccessMonitor` observes every Python-level file open (the `open` audit
event raised by io.open and os.open) while it is active. Opening a forbidden path
raises `ForbiddenArtifactAccess` before the file is read, and every opened path is
recorded so a run can report exactly which files it touched.

Native readers that bypass Python's open (for example pyarrow given a path string)
are invisible to audit hooks, so the canonical data loader always reads through a
Python file object; see data.read_bytes.
"""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Iterable
from pathlib import Path

_lock = threading.Lock()
_active: list["ArtifactAccessMonitor"] = []
_hook_installed = False


class ForbiddenArtifactAccess(PermissionError):
    """A guarded process tried to open a forbidden (test) artifact."""


def _audit_hook(event: str, args: tuple) -> None:
    if event != "open" or not _active:
        return
    raw = args[0] if args else None
    if raw is None or isinstance(raw, int):
        return
    try:
        path = os.path.realpath(os.fsdecode(raw))
    except (TypeError, ValueError):
        return
    for monitor in tuple(_active):
        monitor._observe(path)


def _ensure_hook() -> None:
    global _hook_installed
    with _lock:
        if not _hook_installed:
            sys.addaudithook(_audit_hook)
            _hook_installed = True


class ArtifactAccessMonitor:
    """Context manager that forbids and records file opens."""

    def __init__(self, forbidden: Iterable[Path]):
        paths = [Path(p) for p in forbidden]
        # An .npy artifact may be shipped inside a sibling .zip (see data.open_artifact).
        paths += [p.with_suffix(".zip") for p in paths if p.suffix == ".npy"]
        self.forbidden = frozenset(os.path.realpath(str(p)) for p in paths)
        if not self.forbidden:
            raise ValueError("an access monitor needs at least one forbidden path")
        self.opened: set[str] = set()
        self.violations: list[str] = []

    def _observe(self, path: str) -> None:
        self.opened.add(path)
        if path in self.forbidden:
            self.violations.append(path)
            raise ForbiddenArtifactAccess(f"test artifact opened during training/validation: {path}")

    def __enter__(self) -> "ArtifactAccessMonitor":
        _ensure_hook()
        with _lock:
            _active.append(self)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        with _lock:
            _active.remove(self)

    def opened_under(self, root: Path) -> list[str]:
        prefix = os.path.realpath(str(root)) + os.sep
        return sorted(p for p in self.opened if p.startswith(prefix))
