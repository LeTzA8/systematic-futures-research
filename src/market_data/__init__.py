"""Market data ingestion, normalization, aggregation, and Parquet storage."""

from .ingest import (
    SourceInspection,
    apply_front_schedule,
    build_front_schedule,
    build_roll_sessions,
    inspect_source,
    read_outright_bars,
    sha256_file,
)
from .bars import (
    aggregate_seconds_to_minutes,
    export_canonical_bars,
    reconcile_minute_bars,
)
from .instruments import (
    ES_SPEC,
    NQ_SPEC,
    SUPPORTED_INSTRUMENTS,
    InstrumentSpec,
    get_instrument_spec,
)

__all__ = [
    "SourceInspection",
    "sha256_file",
    "inspect_source",
    "read_outright_bars",
    "build_front_schedule",
    "apply_front_schedule",
    "build_roll_sessions",
    "aggregate_seconds_to_minutes",
    "reconcile_minute_bars",
    "export_canonical_bars",
    "ES_SPEC",
    "NQ_SPEC",
    "SUPPORTED_INSTRUMENTS",
    "InstrumentSpec",
    "get_instrument_spec",
]

