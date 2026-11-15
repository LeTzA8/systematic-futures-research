"""What the operating system itself reports for a process priority.

psutil's ``Process.nice()`` returns a priority class on Windows and a niceness on POSIX, so a test must compare against the
value for the platform it runs on, never one platform's number against the other's.
"""

from __future__ import annotations

import sys

import psutil

WINDOWS = sys.platform == "win32"

_POSIX_NICENESS = {"normal": 0, "below_normal": 10, "idle": 19}


def expected_os_priority(level: str):
    """The value ``psutil.Process(pid).nice()`` must report for a process lowered to ``level``."""
    if WINDOWS:
        return {"normal": psutil.NORMAL_PRIORITY_CLASS, "below_normal": psutil.BELOW_NORMAL_PRIORITY_CLASS,
                "idle": psutil.IDLE_PRIORITY_CLASS}[level]
    return _POSIX_NICENESS[level]


def expected_description(level: str) -> str:
    """The text ``set_process_priority`` returns once it has applied ``level`` on this platform."""
    if WINDOWS:
        return {"below_normal": "windows priority class BELOW_NORMAL", "idle": "windows priority class IDLE"}[level]
    return f"niceness {_POSIX_NICENESS[level]}"


def os_priority(pid: int):
    return psutil.Process(pid).nice()
