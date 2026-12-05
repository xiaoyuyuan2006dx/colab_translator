"""Behavioral contracts for the mechanical pre-merge slimming changes."""

from __future__ import annotations

import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from clients.inference import LlamaServerClient, MockInferenceClient
from core.book_io import parse_txt_book
from core.chunker import (
    GlossaryEntry, TextChunk, build_document_name_registry, mask_plan_occurrences,
    merge_glossaries, parse_glossary, resolve_chunk_glossary, split_japanese_text,
)
from core.config import MODEL_REGISTRY, NamingPolicy
from core.logger import StructuredLogger
from core.prompts import SAKURA_SYSTEM_PROMPT
from core.qc import compute_chunk_max_tokens
from health.monitor import RuntimeHealthMonitor
from ui import app, assets


class TestSlimmingContracts(unittest.TestCase):
    def test_asset_constants_remain_available_from_original_module(self):
        for name in ("UI_CUSTOM_CSS", "_BROWSER_BLOB_DOWNLOAD_JS", "_INIT_THEME_JS", "_TOGGLE_THEME_JS"):
            with self.subTest(name=name):
                self.assertIs(getattr(app, name), getattr(assets, name))
                self.assertIsInstance(getattr(app, name), str)
        self.assertIn(".acgn-scan-box", app.UI_CUSTOM_CSS)
        self.assertIn(".acgn-scan-head", app.UI_CUSTOM_CSS)

    def test_all_glossary_notations_share_constructor_metadata_semantics(self):
        for source in ("manual", "work", "auto"):
            for note in ("", "人名", "kind:general", "kind=PeRsOn reading=みすず", "读音：ミスズ，kind:address"):
                expected = GlossaryEntry("美鈴先輩", "美铃学姐", note=note, source=source)
                for line in (f"美鈴先輩=美铃学姐={note}", f"美鈴先輩->美铃学姐 #{note}"):
                    with self.subTest(source=source, note=note, line=line):
                        self.assertEqual(parse_glossary(line, source=source), [expected])

    def test_registry_only_propagation_matches_explicit_bare_lock_glossary(self):
        texts = (
            (Path(__file__).resolve().parents[1] / "bench_input.txt").read_text(encoding="utf-8"),
            "ことちゃんが笑った。\n「こ、こと、ちゃん？」「こと！」\nわたしのこと。",
            "美鈴先輩は美鈴を呼んだ。\n「みす、美鈴先輩！」",
        )
        manual = parse_glossary("美鈴先輩=美铃学姐=kind:general reading:みすず")
        for text in texts:
            for policy in NamingPolicy:
                registry = build_document_name_registry(text, manual, policy)
                legacy_auto = [GlossaryEntry(stem, stem, source="auto") for stem in registry.safe_bare_stems]
                legacy_glossary = merge_glossaries(manual, legacy_auto)
                for chunk in split_japanese_text(text, 500):
                    expected = resolve_chunk_glossary(chunk.text, legacy_glossary, policy, registry=registry)
                    actual = resolve_chunk_glossary(chunk.text, manual, policy, registry=registry)
                    self.assertEqual(actual, expected)
                    self.assertEqual(mask_plan_occurrences(chunk.text, actual), mask_plan_occurrences(chunk.text, expected))

    def test_text_and_book_scanners_preserve_append_selection_and_empty_contracts(self):
        logger = StructuredLogger(echo_stdout=False)
        spec = MODEL_REGISTRY["sakura-7b"]
        client = MockInferenceClient(tier=spec, logger=logger, simulated_latency_sec=0)
        monitor = RuntimeHealthMonitor(spec, None, "", client, 20, logger)
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = app.create_workbench_controller(client, monitor, logger, storage_root=tmp)
            ctrl.glossary_store.upsert_entry("default", "姫崎先輩", "姫崎先輩")
            source = "第一章\n\n「ことちゃん、姫崎先輩！」\n\n第二章\n\n「アリス様、ありがとう！」"
            path = Path(tmp) / "scanner.txt"
            path.write_text(source, encoding="utf-8")
            book = parse_txt_book(source.encode(), path.name)
            extra = "  ことちゃん=琴音酱=人名\n"
            for selection in ([], ["0"], ["1"], [book.chapters[0].title]):
                chapters = [c for c in book.chapters if not selection or str(c.chapter_index) in selection or c.title in selection]
                text = "\n\n".join(c.jp_text for c in chapters if c.jp_text)
                self.assertEqual(ctrl.scan_candidate_names_for_book(str(path), selection, "default", extra),
                                 ctrl.scan_candidate_names_for_text(text, "default", extra))
            merged, _ = ctrl.scan_candidate_names_for_text(source, "default", extra)
            self.assertEqual(ctrl.scan_candidate_names_for_text(source, "default", merged)[0], merged)
            self.assertEqual(ctrl.scan_candidate_names_for_text("", "default", extra),
                             (extra, "⚠️ 请先粘贴日文原文后再扫描。"))
            self.assertEqual(ctrl.scan_candidate_names_for_book(None, [], "default", extra),
                             (extra, "⚠️ 请先上传日文原书后再扫描。"))

    def test_live_metrics_preserve_fixed_deadline_and_cached_slot_semantics(self):
        logger = StructuredLogger(echo_stdout=False)
        spec = MODEL_REGISTRY["sakura-7b"]
        client = LlamaServerClient("http://127.0.0.1:18080", spec, logger)
        proc = mock.Mock(pid=4242)
        proc.poll.return_value = None
        monitor = RuntimeHealthMonitor(spec, proc, "http://127.0.0.1:18080", client, 20, logger)
        monitor._ensure_telemetry_thread = lambda: None
        monitor._started_mono = 100.0
        client.active_requests = 4
        client.last_inference_mono = 9999.0
        body = b"llamacpp:tokens_predicted_total 123\nllamacpp:requests_processing 2\nllamacpp:requests_deferred 7\n"
        with mock.patch("health.monitor.time.monotonic", return_value=225.0), \
             mock.patch("health.monitor._LOCAL_HTTP_OPENER.open", side_effect=lambda *a, **k: io.BytesIO(body)):
            self.assertEqual(monitor.scrape_metrics_once(), (123, 2, 7, True))
            self.assertEqual(monitor.get_cached_metrics(), (123, 4, 7, True))
            self.assertIn("**自动停机** `17m 后`", monitor.format_status_bar())
            self.assertEqual(monitor._started_mono, 100.0)
            proc.poll.return_value = 1
            self.assertEqual(monitor.get_cached_metrics(), (123, 0, 0, False))


class TestSlimmingInferenceContracts(unittest.IsolatedAsyncioTestCase):
    async def test_shared_restore_qc_preserves_first_and_retry_request_contracts(self):
        class RecordedClient(MockInferenceClient):
            is_mock = False

            async def _raw_chat_completion(self, session, messages, temperature, top_p, frequency_penalty, max_tokens):
                self.requests.append((messages, temperature, top_p, frequency_penalty, max_tokens))
                output = ("N01还在教室里，等待其他人一起回来。" if len(self.requests) == 1 else
                          "N01和Ｎ０２都在教室里，等待其他人一起回来。")
                return output, 30, 10, 20.0

        client = RecordedClient(MODEL_REGISTRY["sakura-7b"], StructuredLogger(echo_stdout=False))
        client.requests = []
        source = "美鈴先輩はことちゃんに笑顔で手を振り、教室へ一緒に向かった。"
        prev_jp = "前文のことちゃん。"
        prev_zh = "这是上一段完整的中文语境。"
        chunk = TextChunk(0, source, "", prev_jp)
        result = await client.translate_single_chunk(
            None, chunk, [], prev_zh_context=prev_zh, temperature=.41, top_p=.72, frequency_penalty=.13,
        )
        self.assertTrue(result.retried)
        self.assertEqual(result.flags, [])
        self.assertEqual(result.text, "美鈴先輩和ことちゃん都在教室里，等待其他人一起回来。")
        first, retry = client.requests
        self.assertEqual(first[1:], (.41, .72, .13, compute_chunk_max_tokens(source)))
        cfg = client.decode_cfg
        self.assertEqual(retry[1:], (cfg.retry_temperature, cfg.retry_top_p, cfg.retry_frequency_penalty,
                                    compute_chunk_max_tokens(source)))
        self.assertEqual(first[0][0], {"role": "system", "content": SAKURA_SYSTEM_PROMPT})
        self.assertEqual(first[0][2], {"role": "assistant", "content": prev_zh})
        self.assertEqual(len(retry[0]), 2)
        self.assertEqual(first[0][-1], retry[0][-1])

    async def test_registry_only_document_path_preserves_glossary_log_count(self):
        logger = StructuredLogger(echo_stdout=False)
        client = MockInferenceClient(MODEL_REGISTRY["sakura-7b"], logger, simulated_latency_sec=0)
        work = [GlossaryEntry("姫崎先輩", "姫崎先輩", source="work")]
        async for event in client.translate_document_stream_events(
            "美鈴先輩は姫崎先輩と笑顔を見せた。", raw_glossary="美鈴=美铃=人名", glossary_entries=work,
        ):
            if event.done:
                self.assertIn("美铃", event.assembled_text)
                self.assertIn("姫崎先輩", event.assembled_text)
        start = next(line for line in logger.lines() if "START |" in line)
        self.assertIn("glossary_total=3", start)
        self.assertNotIn("美鈴", start)
        self.assertNotIn("美铃", start)


if __name__ == "__main__":
    unittest.main()
