"""Content-free phase timing records; no source, glossary, filenames or cache keys."""

from __future__ import annotations

from typing import Mapping

from core.logger import StructuredLogger


_PHASES = frozenset((
    "preprocess", "registry", "queue", "inference", "qc", "retry", "postprocess",
    "ui", "table", "persistence", "export",
))
_COUNTS = frozenset(("chunk", "chunks", "rows", "cache_hit", "attempts", "bytes", "terms", "table_builds", "table_hits"))


def log_stage_timings(logger: StructuredLogger, durations: Mapping[str, float], **counts: int) -> None:
    """Log seconds as milliseconds using a fixed schema and numeric values only.

    ``inference`` covers complete server requests, not GPU-only compute. ``retry``
    covers the whole second attempt and overlaps its inference/QC measurements.
    Queue time covers the local concurrency semaphore, not server-side scheduling.
    """
    if not durations.keys() <= _PHASES or not counts.keys() <= _COUNTS:
        raise ValueError("Unsupported timing field")
    fields = [f"{name}_ms={max(0.0, seconds) * 1000:.3f}" for name, seconds in durations.items()]
    fields.extend(f"{name}={int(value)}" for name, value in counts.items())
    logger.log("TIMING", " | ".join(fields))
