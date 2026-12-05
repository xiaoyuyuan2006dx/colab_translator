"""Dependency-free CPU benchmark for name protection, including adversarial workloads.

Compare an existing workspace snapshot with the current checkout using --repo-root.
Only timings, sizes and integrity results are emitted; source text is never logged.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from pathlib import Path
import statistics
import sys
import time


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    root = args.repo_root.resolve()
    sys.path.insert(0, str(root))
    from core.chunker import (
        GlossaryEntry, build_document_name_registry, mask_plan_occurrences,
        resolve_chunk_glossary, restore_placeholders_detailed, split_japanese_text,
    )

    def metrics(samples):
        ordered = sorted(samples)
        return {"p50_ms": round(statistics.median(ordered), 4),
                "p95_ms": round(ordered[math.ceil(len(ordered) * .95) - 1], 4)}

    def prepare(text, terms=(), registry=None):
        plan = resolve_chunk_glossary(text, terms, registry=registry)
        return mask_plan_occurrences(text, plan)

    text = (root / "bench_input.txt").read_text(encoding="utf-8")
    start = time.perf_counter()
    registry = build_document_name_registry(text)
    first_scan_ms = (time.perf_counter() - start) * 1000
    scans = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        build_document_name_registry(text)
        scans.append((time.perf_counter() - start) * 1000)
    chunks = split_japanese_text(text, target_max_chars=500)
    timings = []
    for chunk in chunks:
        prepare(chunk.text, registry=registry)
        for _ in range(args.repeats):
            start = time.perf_counter()
            masked = prepare(chunk.text, registry=registry)
            timings.append((time.perf_counter() - start) * 1000)
            restored = restore_placeholders_detailed(
                masked.masked_text, masked.placeholder_pairs, masked.expected_counts,
            )
            assert restored.text == chunk.text
            assert not (restored.missing_tokens or restored.extra_tokens or restored.unknown_tokens)

    workloads = []
    for count in (25, 50, 100, 200):
        workloads.append((f"repeated_name_{count}", "美鈴先輩が笑った。" * count, ()))
    for count in (100, 1000, 5000):
        terms = tuple(GlossaryEntry(f"架空人物{i}さん", f"架空人物{i}さん") for i in range(count))
        workloads.append((f"glossary_{count}", "ことちゃんは笑った。" * 40, terms))
    workloads.append(("long_paragraph", "これは普通の文章です。" * 2000, ()))
    stress = {}
    for label, source, terms in workloads:
        prepare(source, terms)
        samples = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            prepare(source, terms)
            samples.append((time.perf_counter() - start) * 1000)
        stress[label] = {"chars": len(source), "terms": len(terms), **metrics(samples)}

    result = {
        "python": platform.python_version(), "platform": platform.platform(),
        "repeats": args.repeats, "timing_scope": "CPU resolve_chunk_glossary + mask_plan_occurrences; excludes import and GPU inference",
        "document": {"chars": len(text), "chunks": len(chunks), "first_scan_ms": round(first_scan_ms, 4),
                     "scan": metrics(scans), "preprocess": metrics(timings), "round_trip": "passed"},
        "stress": stress,
    }
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
