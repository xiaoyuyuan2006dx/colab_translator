"""Integration tests for WorkbenchController workflows and notebook syntax/security invariants."""

from __future__ import annotations

import ast
import base64
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

from core.book_io import parse_txt_book
from core.config import NamingPolicy
from health.monitor import bootstrap_runtime
from ui.app import build_gradio_app, create_workbench_controller


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestWorkbenchControllerAndNotebooks(unittest.IsolatedAsyncioTestCase):
    async def test_manual_edit_relocates_protected_calls_and_limits_qc_exemptions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger, client, monitor, _, _ = bootstrap_runtime(model_tier="sakura-7b", backend_mode="mock")
            logger._echo_stdout = False
            ctrl = create_workbench_controller(infer_client=client, health_monitor=monitor, logger=logger,
                                               storage_root=tmp, default_chunk_chars=200)
            async for _ in ctrl.stream_quick_translate(
                jp_text="ことちゃんが笑った。「こと！」", work_id="default",
                naming_policy_choice="keep_jp_names_and_honorifics", extra_glossary_text="",
                mode_choice="parallel", normalize_quotes=True, yuri_pronoun_alert=True, incognito=True,
            ):
                pass
            ctrl.save_manual_chunk_edit("#1", "“こと！”这是手动编辑后的中文正文，ことことこと。",
                                        "keep_jp_names_and_honorifics", True, True, True)
            self.assertIn("kana_leak", ctrl.quick_session.chunks[0].flags)
            ctrl.save_manual_chunk_edit("#1", "先补一句中文。“こと！”其余都是中文内容。",
                                        "keep_jp_names_and_honorifics", True, True, True)
            self.assertNotIn("kana_leak", ctrl.quick_session.chunks[0].flags)
            self.assertEqual(ctrl.history_store.list_tasks(), [])

    async def test_controller_quick_stream_retune_manual_edit_and_history_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger, client, monitor, _, _ = bootstrap_runtime(
                model_tier="sakura-7b",
                backend_mode="mock",
            )
            logger._echo_stdout = False
            ctrl = create_workbench_controller(
                infer_client=client,
                health_monitor=monitor,
                logger=logger,
                storage_root=tmp,
                default_naming_policy=NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS,
                default_chunk_chars=200,
            )

            jp_input = (
                "「高松燈ちゃん、おはよう！」\n\n"
                + ("千早愛音さんは笑顔で教室の扉を開けて、みんなに挨拶をした。" * 10)
            )
            frames = []
            async for frame in ctrl.stream_quick_translate(
                jp_text=jp_input,
                work_id="default",
                naming_policy_choice="keep_jp_names_and_honorifics（保留日文原名与称呼）",
                extra_glossary_text="",
                mode_choice="parallel（极速并发）",
                normalize_quotes=True,
                yuri_pronoun_alert=True,
                incognito=False,
            ):
                frames.append(frame)

            last_frame = frames[-1]
            zh_full = last_frame[1]
            dd_choices = last_frame[3]
            self.assertGreaterEqual(len(dd_choices), 2)
            self.assertIn("高松燈ちゃん", zh_full)

            # Retune chunk #1 with supplementary glossary
            new_zh, rows, info_md, chunk1_zh, _, _ = await ctrl.retune_selected_chunk(
                chunk_label="#1",
                temperature=0.22,
                frequency_penalty=0.25,
                single_extra_glossary="高松燈ちゃん=小灯酱",
                naming_policy_choice="keep_jp_names_and_honorifics",
                normalize_quotes=True,
                yuri_pronoun_alert=True,
                incognito=False,
            )
            self.assertIn("小灯酱", chunk1_zh)
            self.assertIn("小灯酱", new_zh)
            self.assertIn("已独立重翻第 #1 段", info_md)

            # Save manual edit on chunk #1 and verify SQLite reload preserves it
            edited_full, _, _, _ = ctrl.save_manual_chunk_edit(
                chunk_label="#1",
                edited_zh_text="「手动精修后的第一段译文」",
                naming_policy_choice="keep_jp_names_and_honorifics",
                normalize_quotes=True,
                yuri_pronoun_alert=True,
                incognito=False,
            )
            self.assertIn("“手动精修后的第一段译文”", edited_full)

            hist_rows, hist_choices, first_tid = ctrl.get_history_table_and_choices()
            self.assertEqual(len(hist_rows), 1)
            assert first_tid is not None

            # Clear session and reload from SQLite history
            ctrl.quick_session.chunks.clear()
            reloaded = ctrl.reload_history_into_quick_session(first_tid)
            self.assertIn("“手动精修后的第一段译文”", reloaded[3])
            self.assertEqual(reloaded[9], "“手动精修后的第一段译文”")

            # Verify multi-chapter / selective-chapter book task reload & single-chunk DB sync
            book_raw = (
                "第一章 雨音\n「高松燈ちゃん、おはよう！」\n\n"
                "第二章 晴空\n「千早愛音さん、ありがとう！」\n\n"
                + ("お姉さまは静かに微笑んで紅茶を注いだ。" * 8)
            ).encode("utf-8")
            parsed_book = parse_txt_book(book_raw, "two_chaps.txt")
            book_snap = await ctrl.book_runner.run_async(
                book=parsed_book,
                selected_chapter_indices=[0, 1],
                naming_policy=NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS,
                chunk_max_chars=180,
                incognito=False,
            )
            assert book_snap.history_task_id is not None
            reloaded_book = ctrl.reload_history_into_quick_session(book_snap.history_task_id)
            book_dd_choices = reloaded_book[5]
            self.assertGreaterEqual(len(book_dd_choices), 2)

            # Edit the last chunk (which belongs to Chapter 2, `chapter_index=1`) and ensure SQLite updates!
            last_label = book_dd_choices[-1]
            edited_book_full, _, _, _ = ctrl.save_manual_chunk_edit(
                chunk_label=last_label,
                edited_zh_text="「第二章末段手动精修同步验证」",
                naming_policy_choice="keep_jp_names_and_honorifics",
                normalize_quotes=True,
                yuri_pronoun_alert=True,
                incognito=False,
            )
            self.assertIn("【第一章 雨音】", edited_book_full)
            self.assertIn("【第二章 晴空】", edited_book_full)
            self.assertIn("“第二章末段手动精修同步验证”", edited_book_full)

            persisted_detail = ctrl.history_store.get_task_detail(book_snap.history_task_id)
            assert persisted_detail is not None
            self.assertIn("“第二章末段手动精修同步验证”", persisted_detail.assembled_zh_text)
            self.assertEqual(
                persisted_detail.summary.completed_chunks,
                persisted_detail.summary.total_chunks,
            )

            # Verify saved default work naming policy is NOT overwritten on controller restart
            ctrl.glossary_store.update_naming_policy("default", NamingPolicy.ZH_LOCALIZED)
            ctrl_restarted = create_workbench_controller(
                infer_client=client,
                health_monitor=monitor,
                logger=logger,
                storage_root=tmp,
                default_naming_policy=NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS,
            )
            def_work = ctrl_restarted.glossary_store.get_work("default")
            assert def_work is not None
            self.assertEqual(def_work.naming_policy, NamingPolicy.ZH_LOCALIZED.value)

    async def test_dual_channel_book_export_and_incognito_storage_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger, client, monitor, _, _ = bootstrap_runtime(
                model_tier="sakura-7b",
                backend_mode="mock",
            )
            logger._echo_stdout = False
            ctrl = create_workbench_controller(
                infer_client=client,
                health_monitor=monitor,
                logger=logger,
                storage_root=tmp,
                default_naming_policy=NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS,
                default_chunk_chars=200,
            )

            book_raw = "第一章 晴れのち雨\n「高松燈ちゃん、おはよう！」".encode("utf-8")
            parsed_book = parse_txt_book(book_raw, "dual_export.txt")

            # Normal run: both browser Blob download and storage persistence succeed
            await ctrl.book_runner.run_async(
                book=parsed_book,
                selected_chapter_indices=[0],
                naming_policy=NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS,
                incognito=False,
            )

            # Channel 2: browser Blob payload purely in memory (zero files written to exports/)
            self.assertEqual(list(ctrl.book_runner.export_dir.glob("*")), [])
            status_md, payload_json, fallback_html = ctrl.prepare_browser_download("zh_txt")
            self.assertIn("浏览器直链下载", status_md)
            self.assertIn('id="acgn-dl-fallback"', fallback_html)
            self.assertEqual(list(ctrl.book_runner.export_dir.glob("*")), [])

            payload = json.loads(payload_json)
            self.assertTrue(payload["filename"].endswith("_sakura-7b_CN.txt"))
            self.assertEqual(payload["mime"], "text/plain; charset=utf-8")
            decoded_txt = base64.b64decode(payload["b64"]).decode("utf-8")
            self.assertIn("高松燈ちゃん", decoded_txt)

            # Channel 1: persistent storage write works in normal mode
            save_msg = ctrl.save_book_export_to_storage("zh_epub", incognito=False)
            self.assertIn("已转存至持久化目录", save_msg)
            saved_epubs = list(ctrl.book_runner.export_dir.glob("*.epub"))
            self.assertEqual(len(saved_epubs), 1)
            self.assertTrue(saved_epubs[0].name.endswith("_sakura-7b_CN.epub"))

            # Incognito guard: storage channel MUST block & refuse to write; browser channel STILL works
            blocked_msg = ctrl.save_book_export_to_storage("bi_txt", incognito=True)
            self.assertIn("无痕模式", blocked_msg)
            self.assertEqual(list(ctrl.book_runner.export_dir.glob("*.txt")), [])

            # Incognito book run also blocks storage even if UI flag is False
            await ctrl.book_runner.run_async(
                book=parsed_book,
                selected_chapter_indices=[0],
                incognito=True,
            )
            blocked_run_msg = ctrl.save_book_export_to_storage("zh_txt", incognito=False)
            self.assertIn("无痕模式", blocked_run_msg)
            self.assertEqual(list(ctrl.book_runner.export_dir.glob("*.txt")), [])

            # Browser direct download still succeeds in incognito run with zero disk trace
            incog_dl_md, incog_payload_json, _ = ctrl.prepare_browser_download("bi_epub")
            self.assertIn("浏览器直链下载", incog_dl_md)
            incog_payload = json.loads(incog_payload_json)
            self.assertEqual(incog_payload["mime"], "application/epub+zip")
            self.assertGreater(len(base64.b64decode(incog_payload["b64"])), 100)

            # Privacy redline: logger never captures book title or translated text
            log_dump = logger.dump_text()
            self.assertNotIn("高松燈", log_dump)
            self.assertNotIn("dual_export", log_dump)

    def test_build_gradio_app_wiring_with_stub_gradio(self) -> None:
        """Smoke-test full 5-tab UI construction, Timer polling, and Blob download JS wiring."""
        recorded = {"timer_ticks": [], "then_js": [], "blocks_kwargs": None}

        class _FakeEvent:
            def then(self, fn=None, inputs=None, outputs=None, js=None, queue=None):
                recorded["then_js"].append({"fn": fn, "js": js, "queue": queue})
                return self

        class _FakeComp:
            def __init__(self, *args, **kwargs):
                self.args = args
                self.kwargs = kwargs

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def click(self, *args, **kwargs):
                return _FakeEvent()

            def change(self, *args, **kwargs):
                return _FakeEvent()

            def input(self, *args, **kwargs):
                return _FakeEvent()

            def select(self, *args, **kwargs):
                return _FakeEvent()

            def load(self, *args, **kwargs):
                return _FakeEvent()

        class _FakeBlocks(_FakeComp):
            def __init__(self, title=None, css=None, theme=None):
                super().__init__(title=title, css=css, theme=theme)
                recorded["blocks_kwargs"] = {"title": title, "css": css, "theme": theme}

        class _FakeTimer(_FakeComp):
            def __init__(self, value=1.0, active=True):
                super().__init__(value=value, active=active)
                self.value = value
                self.active = active

            def tick(self, fn=None, inputs=None, outputs=None, queue=None, show_progress=None):
                recorded["timer_ticks"].append(
                    {
                        "value": self.value,
                        "fn": fn,
                        "queue": queue,
                        "show_progress": show_progress,
                    }
                )
                return _FakeEvent()

        class _FakeThemes:
            @staticmethod
            def Soft(primary_hue="slate", secondary_hue="rose", neutral_hue="stone"):
                return ("Soft", primary_hue, secondary_hue, neutral_hue)

        fake_gr = types.ModuleType("gradio")
        fake_gr.Blocks = _FakeBlocks
        fake_gr.Timer = _FakeTimer
        fake_gr.themes = _FakeThemes
        fake_gr.SelectData = object
        fake_gr.update = lambda **kw: kw
        for comp_name in (
            "Row",
            "Column",
            "Tabs",
            "Tab",
            "Accordion",
            "Markdown",
            "Textbox",
            "Dropdown",
            "Checkbox",
            "CheckboxGroup",
            "Radio",
            "Button",
            "Dataframe",
            "Slider",
            "File",
            "HTML",
        ):
            setattr(fake_gr, comp_name, _FakeComp)

        with tempfile.TemporaryDirectory() as tmp:
            logger, client, monitor, _, _ = bootstrap_runtime(
                model_tier="sakura-7b",
                backend_mode="mock",
            )
            logger._echo_stdout = False
            ctrl = create_workbench_controller(
                infer_client=client,
                health_monitor=monitor,
                logger=logger,
                storage_root=tmp,
            )
            prev_gr = sys.modules.get("gradio")
            sys.modules["gradio"] = fake_gr
            try:
                demo = build_gradio_app(ctrl)
            finally:
                if prev_gr is None:
                    sys.modules.pop("gradio", None)
                else:
                    sys.modules["gradio"] = prev_gr

            self.assertIsInstance(demo, _FakeBlocks)
            self.assertIsNotNone(recorded["blocks_kwargs"]["theme"])
            css_text = recorded["blocks_kwargs"]["css"]
            self.assertIn("overscroll-behavior: none", css_text)
            self.assertIn("position: fixed", css_text)
            self.assertIn("grid-template-columns: repeat(5, 168px)", css_text)
            self.assertIn("overflow-y: hidden !important;", css_text)
            self.assertIn('background-image: url("data:image/svg+xml', css_text)
            # Non-blocking lightweight 5s Timer wired to health_bar_md
            self.assertEqual(len(recorded["timer_ticks"]), 1)
            self.assertEqual(recorded["timer_ticks"][0]["value"], 5.0)
            self.assertEqual(recorded["timer_ticks"][0]["queue"], False)
            self.assertEqual(recorded["timer_ticks"][0]["show_progress"], "hidden")
            # Browser Blob direct-download JS wired via `.then(..., js=...)`
            self.assertEqual(len(recorded["then_js"]), 1)
            self.assertIsNone(recorded["then_js"][0]["fn"])
            self.assertIn("URL.createObjectURL", recorded["then_js"][0]["js"])
            # Compact 2-column scanner header CSS present
            self.assertIn(".acgn-scan-head", css_text)

    def test_controller_candidate_name_scanners_pure_python_without_gradio(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger, client, monitor, _, _ = bootstrap_runtime(
                model_tier="sakura-7b",
                backend_mode="mock",
            )
            logger._echo_stdout = False
            ctrl = create_workbench_controller(
                infer_client=client,
                health_monitor=monitor,
                logger=logger,
                storage_root=tmp,
            )

            # Empty quick text returns plain warning string (never NameError on `gr`)
            merged_empty, status_empty = ctrl.scan_candidate_names_for_text("", "default", "")
            self.assertEqual(merged_empty, "")
            self.assertIsInstance(status_empty, str)
            self.assertIn("请先粘贴", status_empty)

            sample_jp = "#藤田ことね\n「ことちゃん、姫崎先輩が呼んでるよ」\nことちゃんは微笑んだ。"
            merged1, status1 = ctrl.scan_candidate_names_for_text(sample_jp, "default", "")
            self.assertIn("藤田ことね=藤田ことね", merged1)
            self.assertIn("ことちゃん=ことちゃん", merged1)
            self.assertIsInstance(status1, str)
            self.assertIn("新增", status1)

            # Second scan deduplicates against existing extra glossary
            merged2, status2 = ctrl.scan_candidate_names_for_text(sample_jp, "default", merged1)
            self.assertEqual(merged2, merged1)
            self.assertIn("未发现新", status2)

            # Book scanner works on uploaded .txt file without Gradio imported (with chapter index selection)
            book_path = Path(tmp) / "sample_book.txt"
            book_path.write_text(
                "第一章\n\n「ことちゃん、おはよう！」\n姫崎先輩は頷いた。\n",
                encoding="utf-8",
            )
            book_merged, book_status = ctrl.scan_candidate_names_for_book(
                str(book_path),
                ["0"],
                "default",
                "",
            )
            self.assertIn("ことちゃん=ことちゃん", book_merged)
            self.assertIn("姫崎先輩=姫崎先輩", book_merged)
            self.assertIsInstance(book_status, str)
            self.assertIn("新增", book_status)

    def test_both_colab_notebooks_valid_ast_and_private_share_redline(self) -> None:
        for nb_name in ("acgn_colab_demo.ipynb", "acgn_colab_pro.ipynb"):
            nb_path = REPO_ROOT / nb_name
            self.assertTrue(nb_path.is_file(), f"Missing {nb_name}")
            nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb_data.get("nbformat"), 4)
            cells = nb_data.get("cells", [])
            self.assertGreaterEqual(len(cells), 3)
            for idx, cell in enumerate(cells):
                if cell.get("cell_type") == "code":
                    src = "".join(cell.get("source", []))
                    # Must parse cleanly as Python 3 syntax
                    ast.parse(src, filename=f"{nb_name}#cell_{idx + 1}")
                    self.assertNotIn("share=True", src)
                    self.assertNotIn('"share": True', src)


if __name__ == "__main__":
    unittest.main()
