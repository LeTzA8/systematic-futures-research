"""Setup sources: the canonical setup table and an illustrative example signal."""

from .schema import CANONICAL_SETUP_COLUMNS, CanonicalSetup, export_canonical_setups
from .example import EXAMPLE_SIGNAL_VERSION, generate_example_setups

__all__ = [
    "CANONICAL_SETUP_COLUMNS",
    "CanonicalSetup",
    "EXAMPLE_SIGNAL_VERSION",
    "export_canonical_setups",
    "generate_example_setups",
]
