"""Model-family specific prompt templates (Murasaki / Sakura v1.0 / HY-MT1.5) & naming policy adaptation."""

from __future__ import annotations

from typing import Dict, List, Sequence

from core.chunker import GlossaryEntry
from core.config import DEFAULT_NAMING_POLICY, NamingPolicy, parse_naming_policy


# Official Sakura v1.0 fine-tuning system prompt MUST remain unchanged to preserve output distribution.
SAKURA_SYSTEM_PROMPT: str = (
    "你是一个轻小说翻译模型，可以流畅通顺地以日本轻小说的风格将日文翻译成简体中文，"
    "并联系上下文正确使用人称代词，不擅自添加原文中没有的代词。"
)

_MURASAKI_NAMING_CLAUSES: Dict[NamingPolicy, str] = {
    NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS: (
        "1. 忠实保留轻小说文风语感、第一人称口吻及细腻的心理与情感细节；除术语表另有显式指定外，"
        "人物姓名（日文汉字、平假名、片假名）及日文称谓/敬称（如 さん/ちゃん/くん/様/さま/先輩/せんぱい/先生/殿/氏/お姉さま/お兄様 等）"
        "一律原样保留日文原文，不音译、不意译、不做繁简字转换；\n"
    ),
    NamingPolicy.KEEP_JP_NAMES_ONLY: (
        "1. 忠实保留轻小说文风语感、第一人称口吻及细腻的心理与情感细节；除术语表另有显式指定外，"
        "人物姓名原样保留日文原字（不做繁简字转换、不音译改写），常见称谓与敬称（如前辈/酱/小姐/大人等）按中文轻小说习惯自然译出；\n"
    ),
    NamingPolicy.ZH_LOCALIZED: (
        "1. 忠实保留轻小说文风语感、人物称谓（如前辈/酱/小姐/大人等）、第一人称口吻及细腻的心理与情感细节；\n"
    ),
}


def build_murasaki_system_prompt(
    naming_policy: NamingPolicy | str = DEFAULT_NAMING_POLICY,
) -> str:
    """Build Murasaki system prompt dynamically tailored to the active NamingPolicy."""
    policy = parse_naming_policy(naming_policy)
    clause_1 = _MURASAKI_NAMING_CLAUSES[policy]
    return (
        "你是一名专业的日文轻小说与ACGN百合同人小说译者。请将用户提供的待翻译日文流畅、自然地翻译为简体中文。\n"
        "翻译规范：\n"
        f"{clause_1}"
        "2. 严格保持女性角色人称代词一致性（正确使用“她”，避免误译为“他”），不擅自添加原文中没有的主语或代词；\n"
        "3. 严格保留原文段落结构与换行，不删改、不审查、不浓缩原文内容；\n"
        "4. 仅输出【待翻译日文】对应的简体中文译文，绝不重复翻译前文语境，不附加任何标签、注释或解释。"
    )


# Backward-compatible constant using localized clause
MURASAKI_SYSTEM_PROMPT: str = build_murasaki_system_prompt(NamingPolicy.ZH_LOCALIZED)


def build_chat_messages(
    family: str,
    chunk_text: str,
    matched_glossary: Sequence[GlossaryEntry],
    prev_jp_context: str = "",
    prev_zh_context: str = "",
    naming_policy: NamingPolicy | str = DEFAULT_NAMING_POLICY,
) -> List[Dict[str, str]]:
    """Construct Chat Messages for Murasaki, Sakura v1.0, or HY-MT1.5."""
    policy = parse_naming_policy(naming_policy)

    if family == "murasaki":
        blocks: List[str] = []
        if prev_jp_context and prev_zh_context:
            blocks.append(
                f"【前文语境（只读勿重译）】\n原文：{prev_jp_context}\n译文：{prev_zh_context}"
            )
        elif prev_jp_context:
            blocks.append(f"【前文语境（只读勿重译）】\n{prev_jp_context}")

        if matched_glossary:
            g_lines = [
                f"{g.src} => {g.dst}（{g.note}）" if g.note else f"{g.src} => {g.dst}"
                for g in matched_glossary
            ]
            blocks.append(
                "【术语与人名表（原文 => 译文（性别/称谓备注））】\n" + "\n".join(g_lines)
            )

        blocks.append(f"【待翻译日文】\n{chunk_text}")
        return [
            {"role": "system", "content": build_murasaki_system_prompt(policy)},
            {"role": "user", "content": "\n\n".join(blocks)},
        ]

    if family == "sakura":
        # Sakura v1.0 keeps SAKURA_SYSTEM_PROMPT untouched and relies on native [Glossary]
        # where `matched_glossary` already merges manual terms + auto-locked JP name/honorific pairs.
        prefix_blocks: List[str] = []
        if prev_jp_context and prev_zh_context:
            prefix_blocks.append(
                "【前文参考语境（仅供统一称谓与人称代词，请勿重复翻译）】\n"
                f"日文：{prev_jp_context}\n中文：{prev_zh_context}"
            )
        elif prev_jp_context:
            prefix_blocks.append(
                f"【前文参考语境（仅供理解上下文，请勿重复翻译）】\n{prev_jp_context}"
            )

        if matched_glossary:
            g_lines = [
                f"{g.src}->{g.dst} #{g.note}"
                if (g.note and g.source != "auto")
                else f"{g.src}->{g.dst}"
                for g in matched_glossary
            ]
            if policy == NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS:
                instr = "根据以上术语表的对应关系（人名及日文称呼/敬称严格保留日文原文，不音译、不意译），把下面的日文文本翻译成中文："
            elif policy == NamingPolicy.KEEP_JP_NAMES_ONLY:
                instr = "根据以上术语表的对应关系（人名严格保留日文原文，不音译、不改写），把下面的日文文本翻译成中文："
            else:
                instr = "根据以上术语表的对应关系，把下面的日文文本翻译成中文："
            task_section = "[Glossary]\n" + "\n".join(g_lines) + f"\n\n{instr}\n{chunk_text}"
        else:
            if policy == NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS:
                task_section = (
                    "将下面的日文文本翻译成中文（人名及日文称呼/敬称严格保留日文原文，不音译、不意译）：\n"
                    f"{chunk_text}"
                )
            elif policy == NamingPolicy.KEEP_JP_NAMES_ONLY:
                task_section = (
                    "将下面的日文文本翻译成中文（人名严格保留日文原文，不音译、不改写）：\n"
                    f"{chunk_text}"
                )
            else:
                task_section = f"将下面的日文文本翻译成中文：\n{chunk_text}"

        prefix_blocks.append(task_section)
        return [
            {"role": "system", "content": SAKURA_SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(prefix_blocks)},
        ]

    if family == "hymt":
        ref_lines: List[str] = []
        if prev_jp_context and prev_zh_context:
            one_line_jp = prev_jp_context.replace("\n", " ").strip()
            one_line_zh = prev_zh_context.replace("\n", " ").strip()
            if one_line_jp and one_line_zh:
                ref_lines.append(f"{one_line_jp} 翻译成{one_line_zh}")
        for g in matched_glossary:
            ref_lines.append(f"{g.src} 翻译成{g.dst}")

        if policy == NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS:
            hymt_instr = (
                "将以下文本翻译为Chinese（人名及日文称呼/敬称严格保留日文原文，不音译、不意译），"
                "注意只需要输出翻译后的结果，不要额外解释：\n"
            )
        elif policy == NamingPolicy.KEEP_JP_NAMES_ONLY:
            hymt_instr = (
                "将以下文本翻译为Chinese（人名严格保留日文原文，不音译、不改写），"
                "注意只需要输出翻译后的结果，不要额外解释：\n"
            )
        else:
            hymt_instr = "将以下文本翻译为Chinese，注意只需要输出翻译后的结果，不要额外解释：\n"

        if ref_lines:
            user_content = (
                "参考下面的翻译：\n"
                + "\n".join(ref_lines)
                + "\n"
                + hymt_instr
                + chunk_text
            )
        else:
            user_content = hymt_instr + chunk_text
        return [{"role": "user", "content": user_content}]

    raise ValueError(f"Unsupported model family: {family}")
