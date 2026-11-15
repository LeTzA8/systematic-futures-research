"""Automation error types shared by the domain modules."""

from __future__ import annotations


class AutomationConfigError(ValueError):
    """The requested Automation configuration is invalid or unsupported (a user error, never a server fault)."""
