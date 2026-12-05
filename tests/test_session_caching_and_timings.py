"""Session-local cache invalidation, stale request isolation and content-free telemetry."""
from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

from clients.inference import DocumentStreamEvent, MockInferenceClient
from core.chunker import GlossaryEntry, TextChunk
from core.config import MODEL_REGISTRY, NamingPolicy
from core.logger import StructuredLogger
from core.qc import ChunkTranslationResult
from core.timing import log_stage_timings
from health.monitor import RuntimeHealthMonitor
from ui import app


def chunk(index=0, source="ことちゃんが笑った。", text="这是中文译文。"):
    return ChunkTranslationResult(index, len(source), 0, text, "\n", .125, 0, 0, 0, False, [], src_text=source)


def controller(root, client=None, logger=None):
    logger = logger or StructuredLogger(echo_stdout=False)
    client = client or MockInferenceClient(MODEL_REGISTRY["sakura-7b"], logger, simulated_latency_sec=0)
    monitor = RuntimeHealthMonitor(client.tier, None, "", client, 20, logger)
    ctrl = app.create_workbench_controller(client, monitor, logger, storage_root=root)
    ctrl.quick_session = app.QuickSessionState(chunks=[chunk(), chunk(1, "「こ、こと、ちゃん？」")])
    return ctrl


class TestSessionCaches(unittest.TestCase):
    def test_registry_hits_and_all_semantic_inputs_invalidate(self):
        with tempfile.TemporaryDirectory() as root:
            ctrl = controller(root)
            with mock.patch.object(app, "build_document_name_registry", wraps=app.build_document_name_registry) as build:
                def edit(extra="", policy="keep_jp_names_and_honorifics"):
                    ctrl.save_manual_chunk_edit("#1", "这是手动编辑后的中文正文。", policy, True, True, True, extra)
                edit(); edit()
                self.assertEqual(build.call_count, 1)
                for note, target in (("kind:person reading:こと", "琴音酱"), ("kind:person reading:こと", "小琴酱"),
                                     ("kind:person reading:ことね", "小琴酱"), ("kind:general reading:ことね", "小琴酱")):
                    ctrl.glossary_store.upsert_entry("default", "ことちゃん", target, note)
                    before = build.call_count; edit(); edit()
                    self.assertEqual(build.call_count, before + 1)
                for extra in ("ことちゃん=临时译名=kind:person", ""):
                    before = build.call_count; edit(extra); edit(extra)
                    self.assertEqual(build.call_count, before + 1)
                before = build.call_count; edit(policy="keep_jp_names_only")
                self.assertEqual(build.call_count, before + 1)
                ctrl.quick_session.chunks[0].src_text += "新しい文章。"
                before = build.call_count; edit(policy="keep_jp_names_only")
                self.assertEqual(build.call_count, before + 1)
                other = ctrl.glossary_store.create_work("别的作品")
                ctrl.quick_session.work_id = other.work_id
                before = build.call_count; edit(policy="keep_jp_names_only")
                self.assertEqual(build.call_count, before + 1)

    def test_cache_ownership_clear_reload_and_other_controllers(self):
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as other_root:
            ctrl = controller(root); other = controller(other_root)
            policy = NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS
            old = ctrl.quick_session
            first = ctrl._registry_for_session(old, [], policy)
            self.assertIs(first, ctrl._registry_for_session(old, [], policy))
            self.assertIsNot(first, other._registry_for_session(other.quick_session, [], policy))
            ctrl._clear_quick_session()
            self.assertIsNone(ctrl._session_cache.registry)
            with self.assertRaises(ValueError):
                ctrl._registry_for_session(old, [], policy)
            task = ctrl.history_store.record_quick_task(
                title="历史", work_id="default", work_title="默认", model_tier="sakura-7b",
                naming_policy=policy.value, mode="parallel", normalize_quotes=True, yuri_pronoun_alert=True,
                extra_glossary_text="", source_jp_text=old.chunks[0].src_text,
                assembled_zh_text=old.chunks[0].text, chunks=old.chunks, elapsed_sec=1,
            )
            ctrl.reload_history_into_quick_session(task)
            self.assertIsNone(ctrl._session_cache.registry)
            self.assertIsNot(first, ctrl._registry_for_session(ctrl.quick_session, [], policy))

    def test_table_hit_defensive_copy_and_display_field_invalidation(self):
        with tempfile.TemporaryDirectory() as root:
            ctrl = controller(root); sess = ctrl.quick_session
            with mock.patch.object(ctrl, "build_bilingual_table_rows", wraps=ctrl.build_bilingual_table_rows) as build:
                rows = ctrl._table_for_session(sess, sess.chunks)
                expected = [r[:] for r in rows]
                rows[0][1] = "外部修改"; rows.append(["外部追加"])
                self.assertEqual(ctrl._table_for_session(sess, sess.chunks), expected)
                self.assertEqual(build.call_count, 1)
                changes = (("text", "新的中文译文。"), ("src_text", "姫崎先輩が来た。"),
                           ("elapsed_sec", 1.25), ("index", 3))
                for field, value in changes:
                    setattr(sess.chunks[0], field, value)
                    before = build.call_count
                    self.assertEqual(ctrl._table_for_session(sess, sess.chunks), app.WorkbenchController.build_bilingual_table_rows(sess.chunks))
                    self.assertEqual(build.call_count, before + 1)
                sess.chunks[0].flags.append("kana_leak")
                before = build.call_count; ctrl._table_for_session(sess, sess.chunks)
                self.assertEqual(build.call_count, before + 1)
                sess.chunks.reverse()
                before = build.call_count; ctrl._table_for_session(sess, sess.chunks)
                self.assertEqual(build.call_count, before + 1)
                ctrl._invalidate_session_caches()
                before = build.call_count; ctrl._table_for_session(sess, sess.chunks)
                self.assertEqual(build.call_count, before + 1)

    def test_registry_completion_cannot_publish_into_replaced_session(self):
        with tempfile.TemporaryDirectory() as root:
            ctrl = controller(root); old = ctrl.quick_session
            build = app.build_document_name_registry
            def switch(*args, **kwargs):
                result = build(*args, **kwargs)
                ctrl._clear_quick_session()
                return result
            with mock.patch.object(app, "build_document_name_registry", side_effect=switch):
                with self.assertRaises(ValueError):
                    ctrl._registry_for_session(old, [], NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS)
            self.assertIsNone(ctrl._session_cache.registry)
            self.assertIs(ctrl._session_cache.owner, ctrl.quick_session)

    def test_registry_rejects_source_or_work_changed_during_build(self):
        for field in ("source", "work"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as root:
                ctrl = controller(root); session = ctrl.quick_session
                build = app.build_document_name_registry
                def change(*args, **kwargs):
                    registry = build(*args, **kwargs)
                    if field == "source": session.chunks[0].src_text = "姫崎先輩が来た。"
                    else: session.work_id = "changed"
                    return registry
                with mock.patch.object(app, "build_document_name_registry", side_effect=change):
                    with self.assertRaises(ValueError):
                        ctrl._registry_for_session(session, [], NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS)
                self.assertIsNone(ctrl._session_cache.registry)


class TestAsyncSessionAndTiming(unittest.IsolatedAsyncioTestCase):
    async def test_real_heartbeat_refreshes_in_place_mutation(self):
        class Slow(MockInferenceClient):
            async def _raw_chat_completion(self, **kwargs):
                self.calls += 1
                if self.calls > 1: await asyncio.sleep(.35)
                return "这是一个正常的中文段落，角色走过安静的街道，看见远处的校园。朋友正在门口等候，两人一起走进教室，准备开始新一天的学习。", 1, 1, 1
            async def translate_document_stream_events(self, **kwargs):
                kwargs["heartbeat_interval_sec"] = .01
                async for event in super().translate_document_stream_events(**kwargs): yield event
        with tempfile.TemporaryDirectory() as root:
            logger = StructuredLogger(echo_stdout=False)
            client = Slow(MODEL_REGISTRY["sakura-7b"], logger); client.calls = 0
            ctrl = controller(root, client, logger); ctrl.default_chunk_chars = 150
            stream = ctrl.stream_quick_translate("今日は晴れで、私は学校へ向かっている。" * 20, "default", "keep_jp_names_and_honorifics", "", "parallel", True, True, True)
            try:
                async for frame in stream:
                    if ctrl.quick_session.chunks:
                        ctrl.quick_session.chunks[0].flags.append("manual_flag")
                        following = await anext(stream)
                        self.assertIn("manual_flag", following[2][0][0])
                        break
            finally:
                await stream.aclose()

    async def test_heartbeats_reuse_rows_but_same_count_edits_refresh(self):
        class Events(MockInferenceClient):
            async def translate_document_stream_events(self, **kwargs):
                row = chunk()
                for _ in range(8):
                    yield DocumentStreamEvent("处理中", row.text, [row])
                row.flags.append("kana_leak")
                yield DocumentStreamEvent("已更新", row.text, [row])
                yield DocumentStreamEvent("完成", row.text, [row], done=True)
        with tempfile.TemporaryDirectory() as root:
            logger = StructuredLogger(echo_stdout=False)
            client = Events(MODEL_REGISTRY["sakura-7b"], logger, simulated_latency_sec=0)
            ctrl = controller(root, client, logger)
            with mock.patch.object(ctrl, "build_bilingual_table_rows", wraps=ctrl.build_bilingual_table_rows) as build:
                frames = [f async for f in ctrl.stream_quick_translate("ことちゃんが笑った。", "default", "keep_jp_names_and_honorifics", "", "parallel", True, True, True)]
                self.assertEqual(build.call_count, 2)
            self.assertNotIn("kana_leak", frames[1][2][0][0])
            self.assertIn("kana_leak", frames[-1][2][0][0])
            self.assertEqual(ctrl.history_store.list_tasks(), [])

    async def test_stale_retune_cannot_overwrite_cleared_session(self):
        entered = asyncio.Event(); release = asyncio.Event()
        class Slow(MockInferenceClient):
            async def retranslate_single_chunk(self, **kwargs):
                entered.set(); await release.wait()
                return chunk(text="旧请求完成")
        with tempfile.TemporaryDirectory() as root:
            logger = StructuredLogger(echo_stdout=False)
            ctrl = controller(root, Slow(MODEL_REGISTRY["sakura-7b"], logger), logger)
            task = asyncio.create_task(ctrl.retune_selected_chunk("#1", .2, 0, "", "keep_jp_names_and_honorifics", True, True, True))
            await entered.wait(); ctrl._clear_quick_session(); release.set()
            with self.assertRaises(ValueError): await task
            self.assertEqual(ctrl.quick_session.chunks, [])
            self.assertIsNone(ctrl._session_cache.registry)

    async def test_retune_cannot_overwrite_a_newer_manual_edit_in_same_session(self):
        entered = asyncio.Event(); release = asyncio.Event()
        class Slow(MockInferenceClient):
            async def retranslate_single_chunk(self, **kwargs):
                entered.set(); await release.wait()
                return chunk(text="旧请求完成")
        with tempfile.TemporaryDirectory() as root:
            logger = StructuredLogger(echo_stdout=False)
            ctrl = controller(root, Slow(MODEL_REGISTRY["sakura-7b"], logger), logger)
            task = asyncio.create_task(ctrl.retune_selected_chunk("#1", .2, 0, "", "keep_jp_names_and_honorifics", True, True, True))
            await entered.wait()
            ctrl.save_manual_chunk_edit("#1", "这是用户更新后的译文。", "keep_jp_names_and_honorifics", True, True, True)
            release.set()
            with self.assertRaises(ValueError): await task
            self.assertEqual(ctrl.quick_session.chunks[0].text, "这是用户更新后的译文。")

    async def test_retune_rejects_in_place_target_or_source_updates(self):
        for field in ("text", "flags", "source"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as root:
                entered = asyncio.Event(); release = asyncio.Event()
                class Slow(MockInferenceClient):
                    async def retranslate_single_chunk(self, **kwargs):
                        entered.set(); await release.wait()
                        return chunk(text="旧请求完成")
                logger = StructuredLogger(echo_stdout=False)
                ctrl = controller(root, Slow(MODEL_REGISTRY["sakura-7b"], logger), logger)
                target = ctrl.quick_session.chunks[0]
                task = asyncio.create_task(ctrl.retune_selected_chunk("#1", .2, 0, "", "keep_jp_names_and_honorifics", True, True, True))
                await entered.wait()
                if field == "text": target.text = "原地更新的人工译文"
                elif field == "flags": target.flags.append("manual_flag")
                else: target.src_text = "姫崎先輩が来た。"
                release.set()
                with self.assertRaises(ValueError): await task
                self.assertNotEqual(ctrl.quick_session.chunks[0].text, "旧请求完成")

    async def test_stale_stream_is_closed_and_cannot_repopulate_session(self):
        closed = []
        class Events(MockInferenceClient):
            async def translate_document_stream_events(self, **kwargs):
                try:
                    while True:
                        yield DocumentStreamEvent("等待", "", [])
                finally:
                    closed.append(True)
        with tempfile.TemporaryDirectory() as root:
            logger = StructuredLogger(echo_stdout=False)
            ctrl = controller(root, Events(MODEL_REGISTRY["sakura-7b"], logger), logger)
            stream = ctrl.stream_quick_translate("ことちゃんが笑った。", "default", "keep_jp_names_and_honorifics", "", "parallel", True, True, True)
            await anext(stream); await anext(stream)
            ctrl._clear_quick_session()
            with self.assertRaises(StopAsyncIteration): await anext(stream)
            self.assertEqual(closed, [True])
            self.assertEqual(ctrl.quick_session.chunks, [])

    async def test_queue_is_task_local_and_timing_records_contain_only_numeric_data(self):
        with tempfile.TemporaryDirectory() as root:
            log_path = Path(root) / "events.log"
            logger = StructuredLogger(log_file=log_path, echo_stdout=False)
            spec = dataclasses.replace(MODEL_REGISTRY["sakura-7b"], parallel=1)
            client = MockInferenceClient(spec, logger, simulated_latency_sec=.003)
            source = "秘密姫先輩はことちゃんと教室で笑っている。" * 25
            async for _ in client.translate_document_stream_events(source, chunk_max_chars=150): pass
            await client.translate_single_chunk(None, TextChunk(0, "秘密姫先輩が来た。", "", ""), [], allow_retry=False)
            timing = [line.split("[TIMING] ", 1)[1] for line in logger.lines() if "[TIMING] " in line]
            self.assertTrue(timing)
            queue_values = []
            for record in timing:
                for field in record.split(" | "):
                    self.assertRegex(field, r"^[a-z_]+=[0-9]+(?:\.[0-9]+)?$")
                    if field.startswith("queue_ms="): queue_values.append(float(field.split("=")[1]))
            self.assertTrue(any(value > 0 for value in queue_values))
            self.assertEqual(queue_values[-1], 0)
            self.assertNotIn("秘密姫", log_path.read_text())
            self.assertNotIn("ことちゃん", log_path.read_text())
            with self.assertRaises(ValueError): log_stage_timings(logger, {"秘密姫": 1})



    async def test_failed_inference_keeps_exception_and_numeric_timing(self):
        class Failed(MockInferenceClient):
            async def _raw_chat_completion(self, **kwargs):
                raise TimeoutError("秘密原文不应进入日志")
        logger = StructuredLogger(echo_stdout=False)
        client = Failed(MODEL_REGISTRY["sakura-7b"], logger)
        with self.assertRaises(TimeoutError):
            await client.translate_single_chunk(None, TextChunk(0, "秘密姫先輩が来た。", "", ""), [])
        timing = next(line for line in logger.lines() if "inference_ms=" in line)
        self.assertIn("attempts=1", timing)
        self.assertNotIn("秘密", logger.dump_text())

    async def test_retry_timing_and_export_records_never_include_payload(self):
        with tempfile.TemporaryDirectory() as root:
            logger = StructuredLogger(echo_stdout=False)
            def responder(*args): return "这是完整的中文译文，但故意省略称呼以触发重翻。"
            client = MockInferenceClient(MODEL_REGISTRY["sakura-7b"], logger, custom_responder=responder, simulated_latency_sec=0)
            result = await client.translate_single_chunk(None, TextChunk(0, "秘密姫先輩が来た。", "", ""), [])
            self.assertTrue(result.retried)
            timing = next(line for line in logger.lines() if "retry_ms=" in line)
            self.assertIn("attempts=2", timing)
            ctrl = controller(root, client, logger)
            from core.book_io import ParsedBook, BookChapter, TranslatedChapterPayload
            book = ParsedBook("txt_book", "秘密标题.txt", "秘密标题", "utf-8", [BookChapter(0, "秘密标题", "秘密原文", 4)])
            ctrl.book_runner.load_book(book)
            ctrl.book_runner._translated_by_idx[0] = TranslatedChapterPayload(0, "秘密标题", "秘密原文", "秘密译文", [("秘密原文", "秘密译文")])
            _, _, payload = ctrl.book_runner.export_bytes("zh_txt")
            self.assertIn("秘密译文".encode(), payload)
            for record in (line for line in logger.lines() if "[TIMING]" in line):
                self.assertNotIn("秘密", record)
            self.assertTrue(any("export_ms=" in line for line in logger.lines()))


if __name__ == '__main__': unittest.main()
