"""Dependency-free before/after benchmark for heartbeat tables and repeated manual edits.

Uses offline events and temporary incognito sessions. Emits timings, call counts and
output digests only; neither source/target text nor glossary/cache contents are logged.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--rows', type=int, default=1000)
    parser.add_argument('--events', type=int, default=50)
    parser.add_argument('--edits', type=int, default=40)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if min(args.rows, args.events, args.edits, args.repeats) < 1:
        parser.error('counts must be positive')
    root = args.repo_root.resolve(); sys.path.insert(0, str(root))
    from clients.inference import DocumentStreamEvent, MockInferenceClient
    from core.chunker import split_japanese_text
    from core.config import MODEL_REGISTRY
    from core.logger import StructuredLogger
    from core.qc import ChunkTranslationResult
    from health.monitor import RuntimeHealthMonitor
    from ui import app

    def row(index, source):
        return ChunkTranslationResult(index, len(source), 0, '这是中文译文。', '\n', .125, 0, 0, 0, False, [], src_text=source)

    def digest(value):
        return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def create(path, client):
        logger = client.logger
        monitor = RuntimeHealthMonitor(client.tier, None, '', client, 20, logger)
        return app.create_workbench_controller(client, monitor, logger, storage_root=path)

    class Events(MockInferenceClient):
        async def translate_document_stream_events(self, **kwargs):
            samples = split_japanese_text((root / 'bench_input.txt').read_text(encoding='utf-8'), 500)
            rows = [row(i, samples[i % len(samples)].text) for i in range(args.rows)]
            for result in rows:
                result.text = '这是用于完整段落预览的中文译文。' * 20
            assembled = '\n'.join(r.text for r in rows)
            for i in range(args.events):
                event = DocumentStreamEvent('离线进度', assembled, rows, done=i == args.events - 1)
                yield event

    async def run_tables():
        durations = []; calls = []; output = None
        for _ in range(args.repeats):
            with tempfile.TemporaryDirectory() as temp:
                client = Events(MODEL_REGISTRY['sakura-7b'], StructuredLogger(echo_stdout=False))
                ctrl = create(temp, client); original = ctrl.build_bilingual_table_rows; count = 0
                def build(chunks):
                    nonlocal count
                    count += 1
                    return original(chunks)
                ctrl.build_bilingual_table_rows = build
                start = time.perf_counter()
                async for frame in ctrl.stream_quick_translate('ことちゃんが笑った。', 'default', 'keep_jp_names_and_honorifics', '', 'parallel', True, True, True):
                    output = frame
                durations.append((time.perf_counter() - start) * 1000); calls.append(count)
        return {'median_ms': statistics.median(durations), 'samples_ms': durations, 'table_builds': calls,
                'output_digest': digest([output[1], output[2], output[3]])}

    def run_edits():
        durations = []; calls = []; output = None
        text = (root / 'bench_input.txt').read_text(encoding='utf-8')
        chunks = split_japanese_text(text, 500)
        for _ in range(args.repeats):
            with tempfile.TemporaryDirectory() as temp:
                client = MockInferenceClient(MODEL_REGISTRY['sakura-7b'], StructuredLogger(echo_stdout=False))
                ctrl = create(temp, client)
                ctrl.quick_session = app.QuickSessionState(chunks=[row(c.index, c.text) for c in chunks])
                original = app.build_document_name_registry; count = 0
                def build(*values, **kwargs):
                    nonlocal count
                    count += 1
                    return original(*values, **kwargs)
                app.build_document_name_registry = build
                start = time.perf_counter()
                try:
                    for _ in range(args.edits):
                        output = ctrl.save_manual_chunk_edit('#1', '这是手动编辑后的中文正文。', 'keep_jp_names_and_honorifics', True, True, True)
                finally:
                    app.build_document_name_registry = original
                durations.append((time.perf_counter() - start) * 1000); calls.append(count)
        return {'median_ms': statistics.median(durations), 'samples_ms': durations, 'registry_builds': calls,
                'output_digest': digest(output[:2])}

    result = {'rows': args.rows, 'events': args.events, 'edits': args.edits, 'repeats': args.repeats,
              'scope': 'Local CPU and offline incognito callbacks; excludes storage setup and GPU inference',
              'heartbeat_tables': asyncio.run(run_tables()), 'manual_edits': run_edits()}
    payload = json.dumps(result, indent=2)
    if args.output: args.output.write_text(payload + '\n', encoding='utf-8')
    print(payload)


if __name__ == '__main__':
    main()
