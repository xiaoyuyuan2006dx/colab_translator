"""Unit tests for core chunker, naming policy auto-locking, 3-family prompts, and masked QC."""

from __future__ import annotations

import unittest

from core.chunker import (
    GlossaryEntry,
    apply_identity_placeholders,
    build_jp_name_lock_entries,
    discover_document_name_locks,
    extract_candidate_glossary_entries,
    extract_jp_name_honorific_candidates,
    format_glossary_entries,
    match_glossary_for_chunk,
    merge_glossaries,
    parse_glossary,
    reconstruct_chunks_text,
    resolve_chunk_glossary,
    restore_identity_placeholders,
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
        self.assertEqual(orig_to_note["まりちゃん"], "女性人名，亲密称呼")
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
        self.assertIn("そこ、N02", masked_auto)
        self.assertIn("｢N01？あの、下着は───｣", masked_auto)
        pair_map = dict(pairs_auto)
        self.assertEqual(pair_map["N01"], "こ、こと、ちゃん")
        self.assertEqual(pair_map["N02"], "ことちゃん")
        restored_auto, missing_auto = restore_identity_placeholders(
            "N02明明在撒娇。\n“N01？那个，内衣───”\n那里，N02笑了。",
            pairs_auto,
        )
        self.assertEqual(
            restored_auto,
            "ことちゃん明明在撒娇。\n“こ、こと、ちゃん？那个，内衣───”\n那里，ことちゃん笑了。",
        )
        self.assertEqual(missing_auto, [])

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
        self.assertIn("ことちゃん=ことちゃん=女性人名，亲密称呼", formatted)


if __name__ == "__main__":
    unittest.main()
