"""Unit tests for Drive/local persistence, incognito/VACUUM history, multi-encoding TXT, and EPUB round-trip."""

from __future__ import annotations

import asyncio
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from clients.inference import MockInferenceClient
from core.book_io import (
    detect_and_decode_txt,
    export_epub_bytes,
    parse_epub_book,
    parse_txt_book,
)
from core.book_pipeline import BookTranslationRunner
from core.chunker import mask_plan_occurrences, resolve_chunk_glossary
from core.config import MODEL_REGISTRY, NamingPolicy
from core.logger import StructuredLogger
from core.qc import ChunkTranslationResult
from storage.glossary_store import WorkGlossaryStore, WorkProfile
from storage.history_store import TranslationHistoryStore
from storage.paths import resolve_storage_root


def _make_sample_japanese_epub() -> bytes:
    """Create a realistic Japanese EPUB 3 archive with CSS, cover placeholder, and <ruby> furigana."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            "<rootfiles>"
            '<rootfile full-path="OEBPS/package.opf" media-type="application/oebps-package+xml"/>'
            "</rootfiles></container>",
        )
        zf.writestr("OEBPS/style/main.css", "body { line-height: 1.8; } .illust { width: 100%; }")
        zf.writestr("OEBPS/images/cover.png", b"\x89PNG\r\n\x1a\nFAKECOVER")
        zf.writestr(
            "OEBPS/nav.xhtml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
            "<body><nav epub:type=\"toc\"><ol>"
            '<li><a href="text/ch1.xhtml">第一話 雨の放課後</a></li>'
            '<li><a href="text/ch2.xhtml">第二話 屋上の約束</a></li>'
            "</ol></nav></body></html>",
        )
        zf.writestr(
            "OEBPS/text/ch1.xhtml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Ch1</title>'
            '<link rel="stylesheet" type="text/css" href="../style/main.css"/></head>'
            '<body><div class="main"><section>'
            "<h1>第一話&nbsp;雨の放課後</h1>"
            "<p>\n  「<ruby>\n    高松燈\n    <rt>たかまつともり</rt>\n  </ruby>ちゃん、一緒に帰ろう？」\n</p>"
            '<div class="illust"><img src="../images/cover.png" alt="illust"/></div>'
            "<ul><li><ruby>美鈴<rt>みすず</rt></ruby>先輩は静かに微笑んだ。</li></ul>"
            "</section></div></body></html>",
        )
        zf.writestr(
            "OEBPS/text/ch2.xhtml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Ch2</title></head>'
            "<body>"
            "<h1>第二話 屋上の約束</h1>"
            "<p>「お姉さま、本当にありがとう！」</p>"
            "</body></html>",
        )
        zf.writestr(
            "OEBPS/package.opf",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            "<dc:title>雨上がりの百合テスト本</dc:title>"
            "<dc:language>ja</dc:language>"
            "</metadata>"
            "<manifest>"
            '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
            '<item id="css" href="style/main.css" media-type="text/css"/>'
            '<item id="img1" href="images/cover.png" media-type="image/png"/>'
            '<item id="c1" href="text/ch1.xhtml#top" media-type="application/xhtml+xml"/>'
            '<item id="c2" href="text/ch2.xhtml" media-type="application/xhtml+xml"/>'
            "</manifest>"
            "<spine>"
            '<itemref idref="c1"/>'
            '<itemref idref="c2"/>'
            "</spine></package>",
        )
    return buf.getvalue()


class TestStorageAndBookPipeline(unittest.IsolatedAsyncioTestCase):
    def test_storage_root_drive_vs_local_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_drive = Path(tmp) / "MyDrive"
            local_root, desc_local = resolve_storage_root(drive_mount_root=fake_drive)
            self.assertIn("本地目录", desc_local)
            self.assertTrue((local_root / "works").exists())

            fake_drive.mkdir(parents=True)
            drive_root, desc_drive = resolve_storage_root(drive_mount_root=fake_drive)
            self.assertEqual(drive_root, fake_drive / "ACGN_Translator")
            self.assertIn("Google Drive", desc_drive)

    def test_work_metadata_survives_import_upsert_rows_and_legacy_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = WorkGlossaryStore(tmp)
            raw = "美鈴先輩=美铃学姐=kind:general\n美鈴=美鈴=reading:みすず"
            store.import_glossary_text("default", raw)
            for stage in ("import", "upsert", "rows"):
                if stage == "upsert":
                    store.upsert_entry("default", "美鈴先輩", "美铃学姐", "kind:general")
                    store.upsert_entry("default", "美鈴", "美鈴", "reading:みすず")
                elif stage == "rows":
                    store.replace_entries_from_rows("default", [["美鈴先輩", "美铃学姐", "kind:general"], ["美鈴", "美鈴", "reading:みすず"]])
                with self.subTest(stage=stage):
                    profile = WorkGlossaryStore(tmp).get_work("default")
                    entries = {e.src: e for e in profile.entries}
                    self.assertEqual(entries["美鈴先輩"].kind, "general")
                    self.assertEqual(entries["美鈴"].reading, "みすず")
                    self.assertTrue(all(e.source == "work" for e in entries.values()))
                    plan = resolve_chunk_glossary("美鈴先輩が来た。", profile.entries)
                    self.assertEqual(mask_plan_occurrences("美鈴先輩が来た。", plan).masked_text, "美鈴先輩が来た。")
                    store.upsert_entry("default", "美鈴先輩", "美铃学姐", "kind:general")
            store.import_glossary_text("default", "美鈴先輩=美铃学姐=kind:person reading:みすず")
            entries = store.get_work("default").entries
            text = "「みす、美鈴先輩！」"
            masked = mask_plan_occurrences(text, resolve_chunk_glossary(text, entries))
            self.assertEqual(masked.placeholder_pairs, [("N01", "美、美铃学姐")])
            profile, _, _ = store.add_jp_name_locks("default", "姫崎")
            self.assertEqual(next(e for e in profile.entries if e.src == "姫崎").source, "work")
        # New explicit fields persist even when not embedded in notes; legacy notes remain readable.
        raw_profile = {"entries": [{"src": "美鈴", "dst": "美鈴", "note": "reading:みすず"},
                                   {"src": "ことね", "dst": "琴音", "kind": "person", "reading": "ことね"}]}
        first = WorkProfile.from_dict(raw_profile)
        second = WorkProfile.from_dict(first.to_dict())
        self.assertEqual(first.entries, second.entries)
        self.assertEqual(next(e for e in second.entries if e.src == "ことね").kind, "person")

    def test_work_glossary_crud_and_name_locks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = WorkGlossaryStore(tmp)
            w = store.create_work("MyGO!!!!!", NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS)
            store.upsert_entry(w.work_id, "千早愛音", "爱音", "手动覆盖译名")

            # One-click lock with overwrite_existing=False keeps manual custom mapping
            prof, added, skipped = store.add_jp_name_locks(
                w.work_id, "高松燈\n千早愛音\n要楽奈", overwrite_existing=False
            )
            self.assertEqual(added, 2)
            self.assertEqual(skipped, 1)
            by_src = {e.src: e.dst for e in prof.entries}
            self.assertEqual(by_src["千早愛音"], "爱音")
            self.assertEqual(by_src["高松燈"], "高松燈")

            exported = store.export_glossary_text(w.work_id)
            self.assertIn("高松燈=高松燈=日文原名锁定", exported)

            # DataFrame `float('nan')` & whitespace work_id guards
            store.replace_entries_from_rows(
                w.work_id,
                [["高松燈", "高松燈", float("nan")], [float("nan"), float("nan"), float("nan")]],
            )
            reloaded_w = store.get_work(w.work_id)
            assert reloaded_w is not None
            self.assertEqual(len(reloaded_w.entries), 1)
            self.assertEqual(reloaded_w.entries[0].note, "")
            self.assertFalse(store.delete_work("   "))

            w2 = store.create_work("第二部作品", NamingPolicy.ZH_LOCALIZED)
            _, imported_cnt = store.import_glossary_text(w2.work_id, exported, merge=False)
            self.assertEqual(imported_cnt, 3)
            self.assertTrue(store.delete_work(w.work_id))

    def test_history_store_incognito_chunk_sync_and_physical_vacuum(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hs = TranslationHistoryStore(tmp)
            secret_marker = "超绝机密百合同人测试段落_XYZ987"
            chunk0 = ChunkTranslationResult(
                index=0,
                src_chars=20,
                matched_terms=1,
                text=f"初始译文_{secret_marker}",
                trailing_sep="\n",
                elapsed_sec=0.5,
                prompt_tokens=30,
                completion_tokens=20,
                tok_per_sec=40.0,
                retried=False,
                flags=[],
                src_text="秘密の日本語原文",
            )

            # 1. Incognito MUST NOT write any row
            incog_id = hs.record_quick_task(
                title="无痕测试",
                work_id="default",
                work_title="默认",
                model_tier="sakura-7b",
                naming_policy="keep_jp_names_and_honorifics",
                mode="parallel",
                normalize_quotes=True,
                yuri_pronoun_alert=True,
                extra_glossary_text="",
                source_jp_text="秘密の日本語原文",
                assembled_zh_text=chunk0.text,
                chunks=[chunk0],
                elapsed_sec=0.5,
                incognito=True,
            )
            self.assertIsNone(incog_id)
            self.assertEqual(len(hs.list_tasks()), 0)

            # 2. Normal save + single-chunk re-translation sync
            tid = hs.record_quick_task(
                title="正常持久化记录",
                work_id="default",
                work_title="默认",
                model_tier="sakura-7b",
                naming_policy="keep_jp_names_and_honorifics",
                mode="parallel",
                normalize_quotes=True,
                yuri_pronoun_alert=True,
                extra_glossary_text="",
                source_jp_text="秘密の日本語原文",
                assembled_zh_text=chunk0.text,
                chunks=[chunk0],
                elapsed_sec=0.5,
                incognito=False,
            )
            self.assertIsNotNone(tid)
            assert tid is not None

            updated_chunk = ChunkTranslationResult(
                index=0,
                src_chars=20,
                matched_terms=2,
                text=f"重翻后精修译文_{secret_marker}",
                trailing_sep="\n",
                elapsed_sec=0.4,
                prompt_tokens=30,
                completion_tokens=22,
                tok_per_sec=55.0,
                retried=False,
                flags=["male_pronoun_detected"],
                src_text="秘密の日本語原文",
            )
            self.assertTrue(hs.update_single_chunk(task_id=tid, chunk_index=0, updated_chunk=updated_chunk))
            detail = hs.get_task_detail(tid)
            assert detail is not None
            self.assertIn("重翻后精修译文", detail.assembled_zh_text)
            self.assertEqual(detail.summary.flags_summary, "male_pronoun_detected:1")

            # 3. Clear all tasks + VACUUM must physically purge text from SQLite file bytes
            self.assertIn(secret_marker.encode("utf-8"), hs.db_path.read_bytes())
            removed = hs.clear_all_tasks()
            self.assertEqual(removed, 1)
            self.assertEqual(len(hs.list_tasks()), 0)
            self.assertNotIn(secret_marker.encode("utf-8"), hs.db_path.read_bytes())

    def test_multi_encoding_txt_detection(self) -> None:
        jp_text = "第一章 始まり\n「高松燈ちゃん、お姉さまと一緒に帰ろう！」\n春の風が吹いていた。"
        for enc, expected in (
            ("utf-8", "utf-8"),
            ("utf-8-sig", "utf-8-sig"),
            ("cp932", "cp932"),
            ("euc_jp", "euc_jp"),
            ("utf-16", "utf-16"),
            ("utf-16-le", "utf-16-le"),
            ("utf-16-be", "utf-16-be"),
        ):
            raw = jp_text.encode(enc)
            decoded, detected = detect_and_decode_txt(raw)
            self.assertEqual(decoded, jp_text, f"Failed round-trip for {enc}")
            self.assertEqual(detected, expected)

    async def test_epub_furigana_roundtrip_selective_chapters_and_midway_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_epub = _make_sample_japanese_epub()
            parsed = parse_epub_book(raw_epub, filename="sample.epub")
            self.assertEqual(parsed.title, "雨上がりの百合テスト本")
            self.assertEqual(len(parsed.chapters), 2)
            # Furigana <rt>たかまつともり</rt> must be stripped from source text sent to LLM
            self.assertIn("「高松燈ちゃん、一緒に帰ろう？」", parsed.chapters[0].jp_text)
            self.assertNotIn("たかまつともり", parsed.chapters[0].jp_text)

            logger = StructuredLogger(echo_stdout=False)
            hs = TranslationHistoryStore(tmp)
            mock_cli = MockInferenceClient(
                MODEL_REGISTRY["sakura-7b"], logger, simulated_latency_sec=0.01
            )
            runner = BookTranslationRunner(
                infer_client=mock_cli,
                history_store=hs,
                logger=logger,
                export_dir=Path(tmp) / "exports",
            )

            # Translate Chapter 1 & 2 and export all 4 formats
            snap = await runner.run_async(
                book=parsed,
                selected_chapter_indices=[0, 1],
                naming_policy=NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS,
            )
            self.assertEqual(snap.status, "completed")
            self.assertEqual(snap.completed_chapters, 2)

            zh_txt_path = runner.export_file("zh_txt")
            bi_txt_path = runner.export_file("bi_txt")
            zh_epub_path = runner.export_file("zh_epub")
            bi_epub_path = runner.export_file("bi_epub")

            self.assertIn("高松燈ちゃん", zh_txt_path.read_text(encoding="utf-8"))
            bi_txt_content = bi_txt_path.read_text(encoding="utf-8")
            self.assertIn("一緒に帰ろう", bi_txt_content)
            # Verify 1 blank line between JP and ZH blocks in bilingual .txt export
            chap0 = runner.get_completed_chapters()[0]
            jp0, zh0 = chap0.bilingual_pairs[0]
            self.assertIn(f"{jp0.strip()}\n\n{zh0.strip()}", bi_txt_content)

            # Verify exported EPUBs preserve CSS/images, nested <section>/<img>, and valid <ul><li>
            reparsed_zh = parse_epub_book(zh_epub_path.read_bytes(), "zh.epub")
            self.assertEqual(len(reparsed_zh.chapters), 2)
            with zipfile.ZipFile(io.BytesIO(zh_epub_path.read_bytes()), "r") as zzh:
                ch1_zh_xml = zzh.read("OEBPS/text/ch1.xhtml").decode("utf-8")
                self.assertIn("../images/cover.png", ch1_zh_xml)
            with zipfile.ZipFile(io.BytesIO(bi_epub_path.read_bytes()), "r") as zbi:
                self.assertIn("OEBPS/style/main.css", zbi.namelist())
                self.assertIn("OEBPS/images/cover.png", zbi.namelist())
                ch1_bi_xml = zbi.read("OEBPS/text/ch1.xhtml").decode("utf-8")
                # Bilingual EPUB preserves original <ruby> furigana AND injects acgn-zh-trans
                self.assertIn("たかまつともり", ch1_bi_xml)
                self.assertIn("acgn-zh-trans", ch1_bi_xml)

            # Verify incognito book run leaves zero SQLite records and zero files in persistent export_dir
            incog_exports = Path(tmp) / "incog_persistent_exports"
            incog_runner = BookTranslationRunner(
                infer_client=mock_cli,
                history_store=hs,
                logger=logger,
                export_dir=incog_exports,
            )
            tasks_before = len(hs.list_tasks())
            await incog_runner.run_async(
                book=parsed,
                selected_chapter_indices=[1],
                incognito=True,
            )
            self.assertEqual(len(hs.list_tasks()), tasks_before)
            ephem_file = incog_runner.export_file("zh_txt")
            self.assertTrue(ephem_file.exists())
            self.assertEqual(list(incog_exports.glob("*")), [])

            # Test mid-way safe cancellation: slow down mock client, cancel after chapter 1 finishes
            slow_cli = MockInferenceClient(
                MODEL_REGISTRY["sakura-7b"], logger, simulated_latency_sec=0.08
            )
            cancel_runner = BookTranslationRunner(
                infer_client=slow_cli,
                history_store=hs,
                logger=logger,
                export_dir=Path(tmp) / "exports2",
            )
            multi_chap_txt = "\n\n".join(
                f"第{i}章 タイトル\n「高松燈ちゃん、ありがとう！」" for i in range(1, 6)
            ).encode("utf-8")
            big_book = parse_txt_book(multi_chap_txt, "multi.txt")
            cancel_runner.load_book(big_book)
            cancel_runner.start_background(naming_policy=NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS)

            for _ in range(40):
                await asyncio.sleep(0.03)
                if cancel_runner.get_snapshot().completed_chapters >= 1:
                    cancel_runner.cancel()
                    break

            for _ in range(40):
                if not cancel_runner.is_running:
                    break
                await asyncio.sleep(0.03)

            cancelled_snap = cancel_runner.get_snapshot()
            self.assertEqual(cancelled_snap.status, "cancelled")
            self.assertGreaterEqual(cancelled_snap.completed_chapters, 1)
            self.assertLess(cancelled_snap.completed_chapters, 5)
            # Completed chapters before cancel MUST still be exportable!
            partial_export = cancel_runner.export_file("zh_txt")
            self.assertTrue(partial_export.exists())


if __name__ == "__main__":
    unittest.main()
