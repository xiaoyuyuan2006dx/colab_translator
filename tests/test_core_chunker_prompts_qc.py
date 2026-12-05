"""Unit tests for core chunker, naming policy auto-locking, 3-family prompts, and masked QC."""

from __future__ import annotations

import unittest

from core.chunker import (
    GlossaryEntry,
    ProtectedOccurrence,
    apply_identity_placeholders,
    align_stutter_occurrences,
    locate_rendered_intervals,
    build_document_name_registry,
    build_jp_name_lock_entries,
    discover_document_name_locks,
    extract_candidate_glossary_entries,
    extract_jp_name_honorific_candidates,
    format_glossary_entries,
    mask_plan_occurrences,
    match_glossary_for_chunk,
    merge_glossaries,
    parse_glossary,
    reconstruct_chunks_text,
    resolve_chunk_glossary,
    resolve_overlapping_occurrences,
    restore_identity_placeholders,
    restore_placeholders_detailed,
    split_japanese_text,
)
from core.config import DECODE_BASELINE, NamingPolicy
from core.prompts import SAKURA_SYSTEM_PROMPT, build_chat_messages
from core.qc import evaluate_qc_flags, postprocess_chunk_text


class TestChunkerAndNamingPolicy(unittest.TestCase):
    def test_lossless_chunk_splitting_and_reconstruction(self) -> None:
        dialogue_heavy = (
            "「高松燈ちゃん、今日は一緒に帰ろう？」\n"
            "千早愛音さんは微笑みながら手を差し伸べた。\n\n"
            + ("『本当にいいの？』と彼女は何度も問い返しながら、夕暮れの坂道をゆっくりと歩いていった。" * 18)
            + "\n\n\n"
            "「うん、約束だよ！」"
        )
        chunks = split_japanese_text(dialogue_heavy, target_max_chars=300)
        self.assertGreaterEqual(len(chunks), 3)
        rebuilt = reconstruct_chunks_text((c.text, c.trailing_sep) for c in chunks)
        self.assertEqual(rebuilt, dialogue_heavy)
        # Subsequent chunks must carry non-empty previous Japanese context
        self.assertEqual(chunks[0].prev_jp_context, "")
        self.assertTrue(len(chunks[1].prev_jp_context) > 0)

    def test_candidate_extraction_rejects_false_positives(self) -> None:
        sample = (
            "「ひまりちゃん、それに美鈴先輩とアリス様も来たよ！」\n"
            "今日はたくさん食べて、ちゃんと休んでね。お疲れ様でした。様子を見る。でも先輩は微笑んだ。\n"
            "彼氏がいるの？この有様だ。真っ逆さまに落ちる。絶対に許さん！逃さんぞ。"
        )
        cands = extract_jp_name_honorific_candidates(sample)
        full_matches = [c[0] for c in cands]
        self.assertIn("ひまりちゃん", full_matches)
        self.assertIn("美鈴先輩", full_matches)
        self.assertIn("アリス様", full_matches)
        self.assertIn("先輩", full_matches)
        for false_pos in (
            "たくさん",
            "ちゃんと",
            "お疲れ様",
            "疲れ様",
            "様子",
            "でも先輩",
            "それに美鈴先輩",
            "彼氏",
            "有様",
            "逆さま",
            "真っ逆さま",
            "許さん",
            "逃さん",
        ):
            self.assertNotIn(false_pos, full_matches)

    def test_offset_aware_manual_glossary_and_given_name_preservation(self) -> None:
        # Scenario A: Two characters sharing `さん` where only one has a manual entry
        chunk_a = "千早愛音さんが来た。高松燈さんも来た。"
        manual_a = parse_glossary("千早愛音さん=爱音同学")
        plan_a = resolve_chunk_glossary(
            chunk_a, manual_a, NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS
        )
        by_src_a = {e.src: (e.dst, e.source) for e in plan_a.effective_entries}
        self.assertEqual(by_src_a["千早愛音さん"], ("爱音同学", "manual"))
        self.assertEqual(by_src_a["高松燈さん"], ("高松燈さん", "auto"))
        self.assertEqual(
            evaluate_qc_flags(
                chunk_a,
                "爱音同学来了。高松燈さん也来了。",
                protected_spans=plan_a.protected_spans,
            ),
            [],
        )

        # Scenario B: Full name locked (`長崎そよ=長崎そよ`) + given name with honorific (`そよちゃん`)
        chunk_b = "長崎そよは立ち上がった。「そよちゃん、行こう！」"
        manual_b = parse_glossary("長崎そよ=長崎そよ")
        plan_b1 = resolve_chunk_glossary(
            chunk_b, manual_b, NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS
        )
        self.assertIn("そよちゃん", {e.src for e in plan_b1.auto_entries})
        self.assertEqual(
            evaluate_qc_flags(
                chunk_b,
                "長崎そよ站了起来。“そよちゃん，走吧！”",
                protected_spans=plan_b1.protected_spans,
            ),
            [],
        )
        plan_b2 = resolve_chunk_glossary(
            chunk_b, manual_b, NamingPolicy.KEEP_JP_NAMES_ONLY
        )
        self.assertIn("そよ", {e.src for e in plan_b2.auto_entries})
        self.assertEqual(
            evaluate_qc_flags(
                chunk_b,
                "長崎そよ站了起来。“そよ酱，走吧！”",
                protected_spans=plan_b2.protected_spans,
            ),
            [],
        )

    def test_manual_glossary_strictly_overrides_naming_policy(self) -> None:
        text = "「高松燈ちゃん、美鈴先輩、千早愛音さん、お姉さま！」"
        manual = parse_glossary("美鈴=美铃=女主\n千早愛音さん=爱音同学")

        # Policy 1: keep_jp_names_and_honorifics
        plan_both = resolve_chunk_glossary(
            text, manual, NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS
        )
        mapping_both = {e.src: (e.dst, e.source) for e in plan_both.effective_entries}
        self.assertEqual(mapping_both["千早愛音さん"], ("千早愛音さん" if False else "爱音同学", "manual"))
        self.assertNotIn("千早愛音", mapping_both)
        self.assertEqual(mapping_both["美鈴"], ("美铃", "manual"))
        self.assertEqual(mapping_both["先輩"], ("先輩", "auto"))
        self.assertEqual(mapping_both["高松燈ちゃん"], ("高松燈ちゃん", "auto"))
        self.assertEqual(mapping_both["お姉さま"], ("お姉さま", "auto"))

        # Policy 2: keep_jp_names_only -> locks stems only, never locks standalone お姉さま or suffix
        plan_names = resolve_chunk_glossary(
            text, manual, NamingPolicy.KEEP_JP_NAMES_ONLY
        )
        mapping_names = {e.src: (e.dst, e.source) for e in plan_names.effective_entries}
        self.assertEqual(mapping_names["高松燈"], ("高松燈", "auto"))
        self.assertNotIn("高松燈ちゃん", mapping_names)
        self.assertNotIn("お姉さま", mapping_names)
        self.assertNotIn("先輩", mapping_names)
        self.assertEqual(mapping_names["美鈴"], ("美铃", "manual"))

        # Policy 3: zh_localized -> zero auto entries
        plan_zh = resolve_chunk_glossary(text, manual, NamingPolicy.ZH_LOCALIZED)
        self.assertEqual(len(plan_zh.auto_entries), 0)
        self.assertEqual({e.src for e in plan_zh.effective_entries}, {"千早愛音さん", "美鈴"})

    def test_one_click_jp_name_lock_builder_and_merge_priority(self) -> None:
        pasted = "- 高松燈\n1. 千早愛音、要楽奈\n# comment\n2B\n18号\n長崎そよ"
        locks = build_jp_name_lock_entries(pasted)
        self.assertEqual(
            {e.src: e.dst for e in locks},
            {
                "高松燈": "高松燈",
                "千早愛音": "千早愛音",
                "要楽奈": "要楽奈",
                "2B": "2B",
                "18号": "18号",
                "長崎そよ": "長崎そよ",
            },
        )
        temp_override = parse_glossary("千早愛音=爱音")
        merged = merge_glossaries(temp_override, locks)
        by_src = {e.src: e.dst for e in merged}
        self.assertEqual(by_src["千早愛音"], "爱音")
        self.assertEqual(by_src["高松燈"], "高松燈")

    def test_kotone_temari_marichan_dual_lock_and_cross_chunk_propagation(self) -> None:
        doc = (
            "隣のまりちゃんと私はことねちゃんが好きだ。手毬さんも笑っていた。\n\n"
            "次の日、ことねと手毬は教室でまりと話した。"
        )
        # 1. Chunk 1: mid-sentence hiragana names after Kanji+particle & dual-lock full + stem
        chunk1 = "隣のまりちゃんと私はことねちゃんが好きだ。手毬さんも笑っていた。"
        plan1 = resolve_chunk_glossary(
            chunk1, [], NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS
        )
        map1 = {e.src: e.dst for e in plan1.effective_entries}
        self.assertEqual(map1.get("まりちゃん"), "まりちゃん")
        self.assertEqual(map1.get("まり"), "まり")
        self.assertEqual(map1.get("ことねちゃん"), "ことねちゃん")
        self.assertEqual(map1.get("ことね"), "ことね")
        self.assertEqual(map1.get("手毬さん"), "手毬さん")
        self.assertEqual(map1.get("手毬"), "手毬")

        # 2. Document-level stem discovery propagates bare stems to Chunk 2 without honorifics
        doc_locks = discover_document_name_locks(
            doc, [], NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS
        )
        chunk2 = "次の日、ことねと手毬は教室でまりと話した。"
        plan2 = resolve_chunk_glossary(
            chunk2, doc_locks, NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS
        )
        map2 = {e.src: e.dst for e in plan2.effective_entries}
        self.assertEqual(map2.get("ことね"), "ことね")
        self.assertEqual(map2.get("手毬"), "手毬")
        self.assertEqual(map2.get("まり"), "まり")

    def test_identity_placeholder_shield_and_restore(self) -> None:
        src = "隣のまりちゃんと手毬さんは、ことねに笑顔を見せた。"
        entries = [
            GlossaryEntry(src="まりちゃん", dst="まりちゃん", note="", source="auto"),
            GlossaryEntry(src="手毬さん", dst="手毬さん", note="", source="auto"),
            GlossaryEntry(src="ことね", dst="ことね", note="女性角色", source="manual"),
            GlossaryEntry(src="笑顔", dst="笑容", note="名词", source="manual"),
        ]
        masked, rewritten, pairs = apply_identity_placeholders(src, entries)
        # All locked JP names must be replaced by ASCII tokens; non-identity glossary stays intact
        for jp_name in ("まりちゃん", "手毬さん", "ことね"):
            self.assertNotIn(jp_name, masked)
        self.assertEqual(len(pairs), 3)
        rewritten_map = {e.src: (e.dst, e.note) for e in rewritten}
        self.assertEqual(rewritten_map["笑顔"], ("笑容", "名词"))
        orig_to_note = {orig: rewritten_map[tok][1] for tok, orig in pairs}
        self.assertEqual(orig_to_note["まりちゃん"], "人名，亲昵称呼")
        self.assertEqual(orig_to_note["手毬さん"], "人名，礼貌称呼")
        self.assertEqual(orig_to_note["ことね"], "女性角色")
        for tok, orig in pairs:
            self.assertEqual(rewritten_map[tok][0], tok)

        # Normal restore + fullwidth tolerance + missing detection
        fake_zh = f"旁边的{pairs[0][0]}和{pairs[1][0]}对{pairs[2][0]}露出了笑容。"
        restored, missing = restore_identity_placeholders(fake_zh, pairs)
        self.assertEqual(missing, [])
        for jp_name in ("まりちゃん", "手毬さん", "ことね"):
            self.assertIn(jp_name, restored)

        # Missing placeholder must be reported for QC auto-retry
        broken_zh = f"旁边的{pairs[0][0]}露出了笑容。"
        _, missing2 = restore_identity_placeholders(broken_zh, pairs)
        self.assertEqual(len(missing2), 2)

    def test_hiragana_prefix_stripping_and_common_noun_bare_lock_guard(self) -> None:
        doc = (
            "#藤田ことね\n"
            "そんなことちゃんと、それではことちゃん。弁明することちゃん。\n"
            "不意打ちを受けたことちゃん。再びことちゃんの指。\n"
            "これはこれだから。とことちゃんは言って、変態さんだと笑った。\n"
            "あの日以来、わたしがすることを忘れない。ななみちゃん。はるかちゃん、ともかちゃんもいた。"
        )
        doc_locks = discover_document_name_locks(
            doc, [], NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS
        )
        doc_lock_srcs = {e.src for e in doc_locks}
        # Everyday noun `こと` must NOT be propagated as a bare stem; real 3-char names stay intact
        self.assertNotIn("こと", doc_lock_srcs)
        self.assertNotIn("変態", doc_lock_srcs)
        self.assertIn("ななみ", doc_lock_srcs)
        self.assertIn("はるか", doc_lock_srcs)
        self.assertIn("ともか", doc_lock_srcs)

        plan = resolve_chunk_glossary(doc, doc_locks, NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS)
        auto_srcs = {e.src for e in plan.auto_entries}
        self.assertIn("ことちゃん", auto_srcs)
        self.assertNotIn("こと", auto_srcs)
        self.assertNotIn("変態さん", auto_srcs)
        for bad in ("そんなことちゃん", "それではことちゃん", "することちゃん", "けたことちゃん", "びことちゃん", "とことちゃん"):
            self.assertNotIn(bad, auto_srcs)

        masked, _, _ = apply_identity_placeholders(doc, plan.effective_entries)
        self.assertIn("#藤田ことね", masked)
        self.assertIn("わたしがすることを忘れない", masked)


class TestModelPromptsAndMaskedQC(unittest.TestCase):
    def test_three_model_family_prompts_and_sakura_system_invariance(self) -> None:
        entries = [
            GlossaryEntry(src="高松燈ちゃん", dst="高松燈ちゃん", note="保留日文原名与称呼", source="auto"),
            GlossaryEntry(src="美鈴", dst="美铃", note="女主角", source="manual"),
        ]
        for policy in NamingPolicy:
            # 1. Serial / retune mode: official multi-turn history (system -> user -> assistant -> user)
            sakura_serial = build_chat_messages(
                family="sakura",
                chunk_text="高松燈ちゃんと美鈴",
                matched_glossary=entries,
                prev_jp_context="前文JP",
                prev_zh_context="前文ZH",
                naming_policy=policy,
            )
            self.assertEqual(len(sakura_serial), 4)
            self.assertEqual(sakura_serial[0]["content"], SAKURA_SYSTEM_PROMPT)
            self.assertEqual(sakura_serial[1], {"role": "user", "content": "将下面的日文文本翻译成中文：\n前文JP"})
            self.assertEqual(sakura_serial[2], {"role": "assistant", "content": "前文ZH"})
            self.assertIn(
                "根据以下术语表（可以为空）：\n高松燈ちゃん->高松燈ちゃん #保留日文原名与称呼\n美鈴->美铃 #女主角\n"
                "将下面的日文文本根据对应关系和备注翻译成中文：\n高松燈ちゃんと美鈴",
                sakura_serial[3]["content"],
            )
            self.assertNotIn("【前文参考语境", sakura_serial[3]["content"])

            # 2. Parallel mode (prev_zh_context == ""): NO raw JP context injected
            sakura_parallel = build_chat_messages(
                family="sakura",
                chunk_text="高松燈ちゃんと美鈴",
                matched_glossary=entries,
                prev_jp_context="前文JP",
                prev_zh_context="",
                naming_policy=policy,
            )
            self.assertEqual(len(sakura_parallel), 2)
            self.assertEqual(sakura_parallel[0]["content"], SAKURA_SYSTEM_PROMPT)
            self.assertNotIn("前文JP", sakura_parallel[1]["content"])
            self.assertNotIn("【前文参考语境", sakura_parallel[1]["content"])

        self.assertEqual(DECODE_BASELINE.frequency_penalty, 0.0)
        self.assertAlmostEqual(DECODE_BASELINE.retry_frequency_penalty, 0.32)

        mura_keep = build_chat_messages(
            family="murasaki",
            chunk_text="高松燈ちゃん",
            matched_glossary=entries,
            prev_jp_context="前文JP",
            prev_zh_context="",
            naming_policy=NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS,
        )
        mura_serial = build_chat_messages(
            family="murasaki",
            chunk_text="高松燈ちゃん",
            matched_glossary=entries,
            prev_jp_context="前文JP",
            prev_zh_context="前文ZH",
            naming_policy=NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS,
        )
        mura_zh = build_chat_messages(
            family="murasaki",
            chunk_text="高松燈ちゃん",
            matched_glossary=entries,
            naming_policy=NamingPolicy.ZH_LOCALIZED,
        )
        self.assertIn("一律原样保留日文原文", mura_keep[0]["content"])
        self.assertNotIn("前文JP", mura_keep[1]["content"])
        self.assertNotIn("【前文语境", mura_keep[1]["content"])
        self.assertIn("前文JP", mura_serial[1]["content"])
        self.assertIn("前文ZH", mura_serial[1]["content"])
        self.assertNotIn("一律原样保留日文原文", mura_zh[0]["content"])

        hymt_msgs = build_chat_messages(
            family="hymt",
            chunk_text="高松燈ちゃん",
            matched_glossary=entries,
            naming_policy=NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS,
        )
        self.assertEqual(len(hymt_msgs), 1)
        self.assertIn("高松燈ちゃん 翻译成高松燈ちゃん", hymt_msgs[0]["content"])
        self.assertIn("美鈴 翻译成美铃", hymt_msgs[0]["content"])

    def test_kana_leak_whitelist_masking_prevents_false_alarm_and_catches_real_leak(self) -> None:
        jp_src = "「アリスちゃん、お姉さま、本当にありがとう！」"
        plan = resolve_chunk_glossary(
            jp_src, [], NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS
        )
        # Valid translation keeping katakana/hiragana names & honorifics in short dialogue
        valid_zh = "“アリスちゃん、お姉さま，真的非常感谢！”"
        flags_without_mask = evaluate_qc_flags(jp_src, valid_zh, protected_spans=())
        self.assertIn("kana_leak", flags_without_mask)

        flags_with_mask = evaluate_qc_flags(
            jp_src, valid_zh, protected_spans=plan.protected_spans
        )
        self.assertEqual(flags_with_mask, [])

        # Real untranslated sentence leak MUST still be caught even with mask active
        leaked_zh = "“アリスちゃん、お姉さま、本当にありがとう！”"
        flags_leaked = evaluate_qc_flags(
            jp_src, leaked_zh, protected_spans=plan.protected_spans
        )
        self.assertIn("kana_leak", flags_leaked)

    def test_postprocess_preserves_jp_kanji_and_handles_yuri_pronoun_alert(self) -> None:
        raw = "「高松燈と千早愛音はギターを弾き、他の誰よりも彼女を想った。」"
        zh_clean = "「高松燈与千早愛音弹着吉他，比其他任何人都更思念她。」"
        out, male_alert = postprocess_chunk_text(
            zh_clean,
            normalize_quotes=True,
            yuri_pronoun_alert=True,
            protected_spans=["高松燈", "千早愛音"],
        )
        self.assertEqual(out, "“高松燈与千早愛音弹着吉他，比其他任何人都更思念她。”")
        self.assertFalse(male_alert)

        zh_misgendered = "「高松燈看着他远去的背影。」"
        out2, male_alert2 = postprocess_chunk_text(
            zh_misgendered,
            normalize_quotes=True,
            yuri_pronoun_alert=True,
            protected_spans=["高松燈"],
        )
        # Alert is read-only: never mutates translated text
        self.assertEqual(out2, "“高松燈看着他远去的背影。”")
        self.assertTrue(male_alert2)

    def test_postprocess_normalizes_halfwidth_pixiv_quotes(self) -> None:
        out, _ = postprocess_chunk_text(
            "｢琴、琴音酱？那个，没关系吗？｣",
            normalize_quotes=True,
            yuri_pronoun_alert=False,
        )
        self.assertEqual(out, "“琴、琴音酱？那个，没关系吗？”")

    def test_stutter_tolerant_manual_glossary_matching_and_placeholder_hint(self) -> None:
        chunk = "｢こ、こと、ちゃん？あの、元気？｣"
        manual_keep = parse_glossary("ことちゃん=ことちゃん=女性人名，亲密称呼", source="manual")
        plan_keep = resolve_chunk_glossary(
            chunk, manual_keep, NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS
        )
        self.assertTrue(any(e.src == "ことちゃん" for e in plan_keep.manual_entries))

        masked, rewritten, pairs = apply_identity_placeholders(chunk, plan_keep.effective_entries)
        # Full stuttered surface `こ、こと、ちゃん` MUST be masked as `N01` and restored verbatim
        self.assertEqual(masked, "｢N01？あの、元気？｣")
        self.assertEqual(pairs, [("N01", "こ、こと、ちゃん")])
        self.assertTrue(any(e.src == "N01" and e.dst == "N01" for e in rewritten))
        restored, missing = restore_identity_placeholders("“N01？那个，还好吗？”", pairs)
        self.assertEqual(restored, "“こ、こと、ちゃん？那个，还好吗？”")
        self.assertEqual(missing, [])

        # Mixed chunk: normal `ことちゃん` + stuttered `こ、こと、ちゃん` + false-prefix `そこ、ことちゃん`
        # Must mask BOTH normal and stuttered forms even with ZERO manual glossary (auto-lock)
        mixed_chunk = (
            "ことちゃんがおねだりをしてくれているのに。\n"
            "｢こ、こと、ちゃん？あの、下着は───｣\n"
            "そこ、ことちゃんは笑った。"
        )
        plan_auto = resolve_chunk_glossary(
            mixed_chunk, [], NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS
        )
        masked_auto, _, pairs_auto = apply_identity_placeholders(
            mixed_chunk, plan_auto.effective_entries
        )
        self.assertNotIn("ことちゃん", masked_auto)
        self.assertNotIn("こ、こと、ちゃん", masked_auto)
        # Must NOT eat `こ、` from `そこ、`
        self.assertIn("そこ、N01", masked_auto)
        self.assertIn("｢N02？あの、下着は───｣", masked_auto)
        pair_map = dict(pairs_auto)
        self.assertEqual(pair_map["N01"], "ことちゃん")
        self.assertEqual(pair_map["N02"], "こ、こと、ちゃん")
        restored_auto, missing_auto = restore_identity_placeholders(
            "N01明明在撒娇。\n“N02？那个，内衣───”\n那里，N01笑了。",
            pairs_auto,
        )
        self.assertEqual(
            restored_auto,
            "ことちゃん明明在撒娇。\n“こ、こと、ちゃん？那个，内衣───”\n那里，ことちゃん笑了。",
        )
        self.assertEqual(missing_auto, [])

        # Extended bounded replay stutter patterns: 2-char prefix, mid-word repeat, small-vowel elongation,
        # hiragana+katakana mix, interjection guard, and explicit Kanji reading prefix (no guessing without reading).
        ext_chunk = (
            "「こと、ことちゃん、待って！こぉ、ことちゃぁん！ことちゃ、ちゃん！」\n"
            "「あり、アリス様！あ、アリ、アリス様！」\n"
            "「みす、美鈴先輩！ひっ、姫崎先輩！」\n"
            "「あ、美鈴先輩、こんにちは。」"
        )
        ext_manual = parse_glossary(
            "ことちゃん=ことちゃん\n"
            "アリス様=アリス様\n"
            "美鈴先輩=美鈴先輩=reading:みすず\n"
            "姫崎先輩=姫崎先輩",
            source="manual",
        )
        masked_ext, _, pairs_ext = apply_identity_placeholders(ext_chunk, ext_manual)
        restored_values = [orig for _, orig in pairs_ext]
        self.assertIn("こと、ことちゃん", restored_values)
        self.assertIn("こぉ、ことちゃぁん", restored_values)
        self.assertIn("ことちゃ、ちゃん", restored_values)
        self.assertIn("あり、アリス様", restored_values)
        self.assertIn("アリ、アリス様", restored_values)
        self.assertNotIn("あ、アリ、アリス様", restored_values)
        self.assertIn("みす、美鈴先輩", restored_values)
        # Without explicit reading, `姫崎先輩` is protected cleanly without blindly swallowing `ひっ、`
        self.assertIn("姫崎先輩", restored_values)
        self.assertNotIn("ひっ、姫崎先輩", restored_values)
        self.assertNotIn("あ、美鈴先輩", restored_values)
        self.assertIn("「あ、N", masked_ext)

        # Pure-stutter fallback: chunk with ONLY `こ、こと、ちゃん` and ZERO glossary/registry still protects locally
        pure_stutter_chunk = "｢こ、こと、ちゃん？あの、下着は───｣"
        plan_pure = resolve_chunk_glossary(
            pure_stutter_chunk, [], NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS
        )
        mask_pure = mask_plan_occurrences(pure_stutter_chunk, plan_pure)
        self.assertEqual(mask_pure.masked_text, "｢N01？あの、下着は───｣")
        self.assertEqual(mask_pure.placeholder_pairs, [("N01", "こ、こと、ちゃん")])
        # Must NOT create a global bare `こと` auto entry
        self.assertFalse(any(e.src == "こと" for e in plan_pure.auto_entries))

        manual_zh = parse_glossary("ことちゃん=琴音酱=女性人名", source="manual")
        plan_zh = resolve_chunk_glossary(chunk, manual_zh, NamingPolicy.ZH_LOCALIZED)
        self.assertTrue(any(e.src == "ことちゃん" and e.dst == "琴音酱" for e in plan_zh.effective_entries))

        # Auto entries must NOT stutter-match in match_glossary_for_chunk, and long unrelated gaps must NOT match
        auto_entry = [GlossaryEntry(src="ことちゃん", dst="ことちゃん", note="", source="auto")]
        self.assertEqual(match_glossary_for_chunk(chunk, auto_entry, allow_stutter=True), [])
        self.assertEqual(
            match_glossary_for_chunk("ことは、とても遠いちゃん", manual_keep, allow_stutter=True),
            [],
        )

    def test_extract_candidate_glossary_entries_and_formatting(self) -> None:
        sample = (
            "#学マス #百合 #藤田ことね #秦谷美鈴\n"
            "「ことちゃん、姫崎先輩が呼んでるよ」\n"
            "「ことちゃん、本当にありがとう！」\n"
            "姫崎先輩はベッドの上でアリスに話しかけた。"
            "ベッドの横でアリスが笑い、ベッドの上のアリスを見つめた。ベッド。"
        )
        existing = parse_glossary("藤田ことね=藤田ことね=已有", source="work")
        cands = extract_candidate_glossary_entries(sample, existing_entries=existing)
        cand_srcs = [c.src for c in cands]

        self.assertNotIn("藤田ことね", cand_srcs)  # already in existing
        self.assertNotIn("百合", cand_srcs)       # filtered meta tag
        self.assertNotIn("学マス", cand_srcs)      # filtered fandom tag
        self.assertNotIn("ベッド", cand_srcs)      # filtered common loanword
        self.assertNotIn("こと", cand_srcs)        # filtered common hiragana noun
        self.assertIn("秦谷美鈴", cand_srcs)
        self.assertIn("ことちゃん", cand_srcs)
        self.assertIn("姫崎先輩", cand_srcs)
        self.assertIn("姫崎", cand_srcs)
        self.assertIn("アリス", cand_srcs)

        formatted = format_glossary_entries(cands)
        self.assertIn("秦谷美鈴=秦谷美鈴=标签人名", formatted)
        self.assertIn("ことちゃん=ことちゃん=人名，亲昵称呼", formatted)

    def test_interval_arbitration_prevents_auto_intrusion_into_manual_span(self) -> None:
        # Bug 1 regression: soft manual `美鈴先輩=美铃学姐=kind:general` must NOT be corrupted by auto `美鈴=美鈴`
        chunk = "美鈴先輩は美鈴を呼んだ。"
        manual = parse_glossary("美鈴先輩=美铃学姐=kind:general", source="manual")
        auto_bare = [GlossaryEntry(src="美鈴", dst="美鈴", note="", source="auto")]
        plan = resolve_chunk_glossary(
            chunk, manual + auto_bare, NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS
        )
        mask_res = mask_plan_occurrences(chunk, plan)
        self.assertEqual(mask_res.masked_text, "美鈴先輩はN01を呼んだ。")
        self.assertEqual(mask_res.placeholder_pairs, [("N01", "美鈴")])
        self.assertTrue(any(e.src == "美鈴先輩" and e.dst == "美铃学姐" for e in mask_res.prompt_glossary))
        # Direct `apply_identity_placeholders` call must also preserve the manual span
        masked_direct, _, _ = apply_identity_placeholders(chunk, plan.effective_entries)
        self.assertEqual(masked_direct, "美鈴先輩はN01を呼んだ。")

        # Priority hierarchy: manual(temp=3) > work(2) > auto(1)
        work_entries = parse_glossary("美鈴先輩=美铃前辈", source="work")
        temp_entries = parse_glossary("美鈴先輩=美铃学姐", source="manual")
        plan_prio = resolve_chunk_glossary(
            "美鈴先輩が来た。",
            temp_entries + work_entries,
            NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS,
        )
        mask_prio = mask_plan_occurrences("美鈴先輩が来た。", plan_prio)
        self.assertEqual(mask_prio.placeholder_pairs, [("N01", "美铃学姐")])

    def test_registry_vocative_protection_and_chinese_name_stutter_rendering(self) -> None:
        doc = "ことちゃんが笑った。\n次の場面へ。"
        registry = build_document_name_registry(doc, [], NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS)
        self.assertIn("ことちゃん", registry.full_names)
        self.assertIn("こと", registry.vocative_stems)
        self.assertNotIn("こと", registry.safe_bare_stems)

        # Chunk with NO normal `ことちゃん`, only vocative `「こと！」`, `「こと、待って！」`, stutter, and common noun `こと`
        chunk = "「こと！」「こと、待って！」\n｢こ、こと、ちゃん？｣\nわたしのこと、そういうことがある。"
        plan = resolve_chunk_glossary(
            chunk, [], NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS, registry=registry
        )
        mask_res = mask_plan_occurrences(chunk, plan)
        self.assertIn("「N01！」「N01、待って！」", mask_res.masked_text)
        self.assertIn("｢N02？｣", mask_res.masked_text)
        # Ordinary noun `わたしのこと` / `そういうことがある` MUST remain untouched
        self.assertIn("わたしのこと、そういうことがある。", mask_res.masked_text)
        self.assertEqual(mask_res.expected_counts["N01"], 2)
        self.assertEqual(mask_res.expected_counts["N02"], 1)

        # Conservative Chinese name hard-masking & stutter rendering
        zh_glossary = parse_glossary(
            "ことちゃん=琴音酱=人名\n勘違い=误会",
            source="manual",
        )
        zh_chunk = "｢こ、こと、ちゃん？｣「ことちゃ、ちゃん、それは勘違いだよ。」"
        plan_zh = resolve_chunk_glossary(zh_chunk, zh_glossary, NamingPolicy.ZH_LOCALIZED)
        mask_zh = mask_plan_occurrences(zh_chunk, plan_zh)
        # `ことちゃん` hard-masked: restart -> `琴、琴音酱`, mid-repeat -> conservative `琴音酱`
        # `勘違い=误会` (non-name) stays soft in text & prompt glossary
        self.assertIn("勘違い", mask_zh.masked_text)
        self.assertTrue(any(e.src == "勘違い" and e.dst == "误会" for e in mask_zh.prompt_glossary))
        pair_vals = [orig for _, orig in mask_zh.placeholder_pairs]
        self.assertIn("琴、琴音酱", pair_vals)
        self.assertIn("琴音酱", pair_vals)

    def test_single_pass_restore_prefix_collision_counts_and_interval_qc(self) -> None:
        # 1) N10 vs N100 prefix collision immunity + mixed halfwidth/fullwidth
        pairs = [("N10", "十"), ("N100", "百"), ("N01", "こと")]
        res = restore_placeholders_detailed(
            "N10和N100还有N01与Ｎ０１",
            pairs,
            expected_counts={"N10": 1, "N100": 1, "N01": 2},
        )
        self.assertEqual(res.text, "十和百还有こと与こと")
        self.assertEqual(res.missing_tokens, [])
        self.assertEqual(res.extra_tokens, [])

        # 2) Missing duplicate occurrence count detected
        res_drop = restore_placeholders_detailed(
            "只有一次N01在这里",
            [("N01", "こと")],
            expected_counts={"N01": 2},
        )
        self.assertEqual(res_drop.missing_tokens, ["N01"])

        # 3) Interval-scoped QC exempts ONLY restored `こと` span, still catches unprotected kana elsewhere
        res_qc = restore_placeholders_detailed(
            "「N01！」しかしこれはにほんごのままだよ。",
            [("N01", "こと")],
            expected_counts={"N01": 1},
        )
        flags = evaluate_qc_flags(
            "「こと！」しかしこれはにほんごのままだよ。",
            res_qc.text,
            protected_spans=(),
            protected_intervals=res_qc.restored_spans,
        )
        self.assertIn("kana_leak", flags)


class TestNameProtectionReviewRegressions(unittest.TestCase):
    def mask(self, text, entries=(), policy=NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS, registry=None):
        plan = resolve_chunk_glossary(text, entries, policy, registry=registry)
        return plan, mask_plan_occurrences(text, plan)

    def test_unknown_fallback_does_not_protect_adverbs_or_unrelated_prefixes(self):
        for text in ("「き、きっと、ちゃんとできる。」", "「も、もっと、ちゃんと話して。」",
                     "「さ、さん、さんざんな目に遭った。」", "「さ、さま、さまざまな色がある。」"):
            with self.subTest(text=text):
                _, masked = self.mask(text)
                self.assertEqual(masked.masked_text, text)
                self.assertEqual(masked.placeholder_pairs, [])
        registry = build_document_name_registry("ことちゃんが笑った。")
        for registry_arg in (None, registry):
            for prefix in ("ええと、", "それで、", "あの、"):
                with self.subTest(prefix=prefix, registered=registry_arg is not None):
                    _, masked = self.mask("「" + prefix + "こ、こと、ちゃん？」", registry=registry_arg)
                    self.assertEqual(masked.masked_text, "「" + prefix + "N01？」")
                    self.assertEqual(masked.placeholder_pairs, [("N01", "こ、こと、ちゃん")])

    def test_placeholder_round_trip_reserves_natural_identifiers_and_digit_boundaries(self):
        contexts = (
            "ことちゃん3人。", "ことちゃん３人。", "ことちゃんX3人。", "ことちゃんＸ３人。",
            "ことちゃんの番号はＮ０１とN99とＮ0１です。", "N01Xとことちゃん。",
            "ことちゃんことちゃん3", "ことちゃん3ことちゃん4", "SN01Aとことちゃん。",
            "ことちゃんN99とことちゃんXとことちゃん。",
        )
        for text in contexts:
            with self.subTest(text=text):
                _, masked = self.mask(text)
                restored = restore_placeholders_detailed(
                    masked.masked_text, masked.placeholder_pairs, masked.expected_counts,
                    literal_tokens=masked.literal_tokens,
                )
                self.assertEqual(restored.text, text)
                self.assertFalse(restored.missing_tokens or restored.extra_tokens or restored.unknown_tokens)
                fullwidth = masked.masked_text.translate(str.maketrans(
                    "NX0123456789", "ＮＸ０１２３４５６７８９"))
                restored_fw = restore_placeholders_detailed(
                    fullwidth, masked.placeholder_pairs, masked.expected_counts,
                    literal_tokens=masked.literal_tokens,
                )
                self.assertFalse(restored_fw.missing_tokens or restored_fw.extra_tokens or restored_fw.unknown_tokens)
        # Adjacent independent placeholders must both restore, with no ASCII word-boundary requirement.
        _, masked = self.mask("美鈴先輩", parse_glossary("美鈴=美鈴\n先輩=学姐=kind:address"))
        restored = restore_placeholders_detailed(masked.masked_text, masked.placeholder_pairs, masked.expected_counts)
        self.assertEqual(restored.text, "美鈴学姐")
        # Token-looking text inside the replacement must never be processed a second time.
        restored = restore_placeholders_detailed("N01 N02", [("N01", "N02"), ("N02", "名前")])
        self.assertEqual(restored.text, "N02 名前")

    def test_empty_and_verbatim_outputs_cannot_bypass_integrity_counts(self):
        for text in ("", "こと", "ことことこと"):
            with self.subTest(text=text):
                restored = restore_placeholders_detailed(text, [("N01", "こと")], {"N01": 1})
                self.assertEqual(restored.missing_tokens, ["N01"])
                self.assertEqual(restored.restored_spans, [])
        exact = restore_placeholders_detailed("こと", [("N01", "こと")], {"N01": 1}, allow_verbatim=True)
        self.assertEqual(exact.missing_tokens, [])
        for count in (0, 2, 3):
            with self.subTest(count=count):
                restored = restore_placeholders_detailed("こと" * count, [("N01", "こと")], {"N01": 1}, allow_verbatim=True)
                self.assertEqual(restored.missing_tokens, ["N01"])
                self.assertEqual(restored.restored_spans, [])
        extra = restore_placeholders_detailed("N01Ｎ０１", [("N01", "こと")], {"N01": 1})
        self.assertEqual(extra.extra_tokens, ["N01"])

    def test_note_classification_requires_explicit_name_labels(self):
        for note in ("非人名", "角色心理描写", "人物动作", "不是人名", "非人名称呼"):
            with self.subTest(note=note):
                _, masked = self.mask("気になる人がいる。", parse_glossary("気になる=在意=" + note))
                self.assertEqual(masked.masked_text, "気になる人がいる。")
        for note in ("人名", "女性角色", "kind:person", "kind:address", "人名，亲昵称呼"):
            with self.subTest(note=note):
                _, masked = self.mask("ことねが来た。", parse_glossary("ことね=琴音=" + note))
                self.assertEqual(masked.placeholder_pairs, [("N01", "琴音")])
        _, masked = self.mask("ことちゃんが来た。", parse_glossary("ことちゃん=琴音酱=kind:general"))
        self.assertEqual(masked.masked_text, "ことちゃんが来た。")

    def test_elongation_must_agree_with_the_preceding_kana(self):
        for invalid in ("こぃとちゃん", "こぇとちゃん", "こぁとちゃん", "ことちぉゃん"):
            with self.subTest(invalid=invalid):
                self.assertEqual(align_stutter_occurrences("「" + invalid + "！」", "ことちゃん"), [])
        for valid in ("こぉ、ことちゃぁん", "こ、こと、ちゃん", "ことちゃ、ちゃん"):
            with self.subTest(valid=valid):
                self.assertTrue(align_stutter_occurrences("「" + valid + "！」", "ことちゃん"))
        self.assertEqual(align_stutter_occurrences("「ことちゃ、こ、ちゃん！」", "ことちゃん"), [])

    def test_vocatives_and_names_only_strategy_keep_honorifics_translatable(self):
        registry = build_document_name_registry("ことちゃんが笑った。")
        for follow in ("もう一度！", "のど渇いた？", "待って！", "どうしたの？"):
            with self.subTest(follow=follow):
                _, masked = self.mask("「こと、" + follow + "」", registry=registry)
                self.assertEqual(masked.placeholder_pairs, [("N01", "こと")])
        for noun in ("わたしのこと", "そういうこと", "「こと、という言葉の意味は？」", "「こと、もある。」"):
            with self.subTest(noun=noun):
                _, masked = self.mask(noun, registry=registry)
                self.assertFalse(masked.placeholder_pairs)
        for registry_arg in (None, registry):
            _, masked = self.mask("「こ、こと、ちゃん？」", policy=NamingPolicy.KEEP_JP_NAMES_ONLY, registry=registry_arg)
            self.assertEqual(masked.masked_text, "「N01、ちゃん？」")
            self.assertEqual(masked.placeholder_pairs, [("N01", "こ、こと")])
        _, masked = self.mask("「ことちゃ、ちゃん！」", policy=NamingPolicy.KEEP_JP_NAMES_ONLY, registry=registry)
        self.assertEqual(masked.masked_text, "「N01ちゃ、ちゃん！」")
        self.assertEqual(masked.placeholder_pairs, [("N01", "こと")])
        _, masked = self.mask("「ことちゃんが笑った。ことちゃ、ちゃん！」", policy=NamingPolicy.KEEP_JP_NAMES_ONLY)
        self.assertEqual(masked.masked_text, "「N01ちゃんが笑った。N01ちゃ、ちゃん！」")
        _, masked = self.mask("「ことぉ、ちゃん！」", policy=NamingPolicy.KEEP_JP_NAMES_ONLY, registry=registry)
        self.assertEqual(masked.placeholder_pairs, [("N01", "ことぉ")])
        self.assertEqual(masked.masked_text, "「N01、ちゃん！」")

    def test_halfwidth_kana_stutters_preserve_raw_offsets(self):
        for source, alias in (("ｺ､ｺﾄ､ﾁｬﾝ", "ことちゃん"), ("ｱﾘ､ｱﾘｽ様", "アリス様"),
                              ("ｶﾞ､ｶﾞﾌﾞﾘｴﾙさん", "ガブリエルさん")):
            with self.subTest(source=source):
                text = "前文。｢" + source + "！｣"
                hits = align_stutter_occurrences(text, alias)
                self.assertTrue(hits)
                self.assertEqual(text[hits[0][0]:hits[0][1]], source)
                _, masked = self.mask(text, [GlossaryEntry(alias, alias)])
                self.assertEqual(masked.placeholder_pairs, [("N01", source)])
        _, masked = self.mask("｢ｺ､ｺﾄ､ﾁｬﾝ？｣")
        self.assertEqual(masked.placeholder_pairs, [("N01", "ｺ､ｺﾄ､ﾁｬﾝ")])
        _, masked = self.mask("｢ｺ､ｺﾄ､ﾁｬﾝ？｣", policy=NamingPolicy.KEEP_JP_NAMES_ONLY)
        self.assertEqual(masked.masked_text, "｢N01､ﾁｬﾝ？｣")
        self.assertEqual(masked.placeholder_pairs, [("N01", "ｺ､ｺﾄ")])

    def test_metadata_text_round_trip_in_both_notations(self):
        for source in ("美鈴->美铃 #kind=person reading=みすず", "美鈴=美铃=kind:person reading:みすず"):
            entry = parse_glossary(source)[0]
            self.assertEqual((entry.src, entry.dst, entry.kind, entry.reading), ("美鈴", "美铃", "person", "みすず"))
        entry = GlossaryEntry("ことね", "琴音", kind="person", reading="ことね")
        copy = parse_glossary(format_glossary_entries([entry]))[0]
        self.assertEqual((copy.src, copy.dst, copy.kind, copy.reading), ("ことね", "琴音", "person", "ことね"))

    def test_edit_relocation_is_count_limited_and_rechecks_vocative_positions(self):
        registry = build_document_name_registry("ことちゃんが笑った。")
        src = "ことちゃんが笑った。「こと！」"
        plan, _ = self.mask(src, registry=registry)
        zh = "“こと！”这是手动编辑后的中文正文，ことことこと。"
        intervals = locate_rendered_intervals(zh, plan)
        self.assertEqual(intervals, [(1, 3)])
        self.assertIn("kana_leak", evaluate_qc_flags(src, zh, protected_intervals=intervals))
        # Relocation cannot use stale offsets, or exempt ordinary nouns after the call is removed.
        edited = "先补一句中文。“こと！”其余中文内容。"
        intervals = locate_rendered_intervals(edited, plan)
        start = edited.index("こと")
        self.assertEqual(intervals, [(start, start + 2)])
        self.assertEqual(locate_rendered_intervals("这是中文，そういうこと。", plan), [])

    def test_hard_targets_do_not_create_global_honorific_qc_exemptions(self):
        plan, masked = self.mask("ことちゃんが笑った。")
        self.assertEqual(plan.soft_protected_spans, [])
        restored = restore_placeholders_detailed("N01笑着走进教室。ちゃんちゃん", masked.placeholder_pairs, masked.expected_counts)
        self.assertIn("kana_leak", evaluate_qc_flags(
            "ことちゃんが笑った。", restored.text,
            protected_spans=plan.soft_protected_spans, protected_intervals=restored.restored_spans,
        ))

    def test_token_round_trip_matrix(self):
        from itertools import product
        identifiers = ("", "N01", "Ｎ０１", "N０１", "N99", "N100", "N01X", "SN01A")
        joins = ("", "3", "３", "X", "Ｘ", "N99", "、", "と")
        endings = ("", "3", "３", "X", "Ｘ", "N01", "Ｎ０１", "N100")
        entries = [GlossaryEntry("ことちゃん", "ことちゃん"), GlossaryEntry("アリス様", "アリス様")]
        for identifier, join, ending in product(identifiers, joins, endings):
            text = identifier + "ことちゃん" + join + "アリス様" + ending
            with self.subTest(identifier=identifier, join=join, ending=ending):
                _, masked = self.mask(text, entries)
                restored = restore_placeholders_detailed(masked.masked_text, masked.placeholder_pairs,
                                                        masked.expected_counts, literal_tokens=masked.literal_tokens)
                self.assertEqual(restored.text, text)
                self.assertFalse(restored.missing_tokens or restored.extra_tokens or restored.unknown_tokens)

    def test_interval_arbitration_matches_priority_reference(self):
        import random
        rng = random.Random(1205)
        kinds = {"exact": 0, "stutter": 1, "vocative": 2}
        for _ in range(1000):
            hits = []
            for i in range(30):
                start = rng.randrange(80)
                hits.append(ProtectedOccurrence(
                    start, start + rng.randrange(1, 16), "表层", str(i), "目标", "目标",
                    rng.randrange(1, 4), "auto", rng.choice(tuple(kinds)),
                ))
            expected = []
            for hit in sorted(hits, key=lambda h: (-h.priority, -(h.end - h.start), kinds[h.match_kind], h.start)):
                if not any(hit.start < old.end and hit.end > old.start for old in expected):
                    expected.append(hit)
            expected.sort(key=lambda h: h.start)
            self.assertEqual(resolve_overlapping_occurrences(hits), expected)

    def test_repeated_names_have_linear_unique_candidate_growth(self):
        from unittest.mock import patch
        import core.chunker as chunker
        original = chunker.resolve_overlapping_occurrences
        for count in (25, 50, 100):
            seen = []
            def record(hits):
                seen.append(len(hits))
                return original(hits)
            with patch.object(chunker, "resolve_overlapping_occurrences", side_effect=record):
                plan, masked = self.mask("美鈴先輩が笑った。" * count)
            self.assertLessEqual(max(seen), count * 3)
            self.assertEqual(len(plan.occurrences), count)
            self.assertEqual(sum(masked.expected_counts.values()), count)


if __name__ == "__main__":
    unittest.main()
