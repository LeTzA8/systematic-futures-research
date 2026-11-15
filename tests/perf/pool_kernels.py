"""Importable trial kernels for the pool tests (spawned workers import them by name; keep this module light)."""

import os
import time


def identity(ctx, trial):
    return {"trial": trial, "offset": ctx["offset"], "pid": os.getpid()}


def slow_early_trials(ctx, trial):
    """Earlier trials take longer, so chunks finish out of order."""
    time.sleep(max(0.0, (ctx["count"] - trial) * 0.01))
    return {"trial": trial, "pid": os.getpid()}


def fail_on(ctx, trial):
    if trial == ctx["bad"]:
        raise ValueError(f"boom at trial {trial}")
    return trial


def crash_on(ctx, trial):
    if trial == ctx["bad"]:
        os._exit(7)
    time.sleep(0.01)
    return trial


def sleepy(ctx, trial):
    time.sleep(ctx["seconds"])
    return trial


def quick_first_then_slow(ctx, trial):
    if trial == ctx["first"]:
        return trial
    time.sleep(ctx["seconds"])
    return trial


def not_a_kernel_attribute():  # pragma: no cover - referenced only to prove resolution errors are reported
    pass
