"""Worker process priority (Windows priority classes; POSIX niceness elsewhere).

Workers run below the interactive applications so a browser or video keeps its share while a study runs.  Windows maps the
named levels onto the process priority classes; on POSIX (the Mac development machine) the same names map onto niceness so the
call path can be exercised, but only the Windows behaviour is the target and it has to be validated on Windows.

Raising priority is never done here.  CPU affinity is never changed: on a hybrid CPU forcing workers onto efficiency cores
would need a benchmark that has not been made.
"""

from __future__ import annotations

import sys
from typing import Any

LEVELS = ("normal", "below_normal", "idle")
_POSIX_NICE = {"normal": 0, "below_normal": 10, "idle": 19}


def priority_applied_description(level: str, result: str) -> dict[str, str]:
    return {"requested": level, "result": result}


def set_process_priority(level: str, pid: int | None = None, *, psutil_module: Any = None, platform: str | None = None) -> str:
    """Lower the priority of ``pid`` (default: this process) to ``level``.  Returns what happened; never raises.

    ``psutil_module`` and ``platform`` exist so the Windows branch can be tested with a stand-in on any machine.
    """
    if level not in LEVELS:
        raise ValueError(f"priority level must be one of {', '.join(LEVELS)}, got {level!r}")
    if level == "normal":
        return "unchanged (normal)"
    platform = platform or sys.platform
    try:
        if psutil_module is None:
            import psutil as psutil_module                      # type: ignore[no-redef]
        process = psutil_module.Process(pid) if pid is not None else psutil_module.Process()
        if platform == "win32":
            process.nice(psutil_module.BELOW_NORMAL_PRIORITY_CLASS if level == "below_normal" else psutil_module.IDLE_PRIORITY_CLASS)
            return f"windows priority class {'BELOW_NORMAL' if level == 'below_normal' else 'IDLE'}"
        process.nice(_POSIX_NICE[level])
        return f"niceness {_POSIX_NICE[level]}"
    except Exception as exc:                                    # a missing privilege must not stop a study
        return f"unchanged ({type(exc).__name__}: {exc})"
