"""Lossless Japanese paragraph chunker, glossary matcher, and JP name/honorific auto-locker."""

from __future__ import annotations

import dataclasses
import re
from typing import Iterable, List, Sequence, Set, Tuple

from core.config import (
    DEFAULT_NAMING_POLICY,
    JP_HONORIFIC_SUFFIXES,
    JP_STANDALONE_TITLES,
    NamingPolicy,
    parse_naming_policy,
)


@dataclasses.dataclass(frozen=True)
class GlossaryEntry:
    """Single glossary mapping entry (`src` -> `dst` with optional `note`)."""

    src: str
    dst: str
    note: str = ""
    source: str = "manual"  # "manual" | "auto"


@dataclasses.dataclass(frozen=True)
class TextChunk:
    """Lossless segment of Japanese text preserving exact trailing line breaks."""

    index: int
    text: str
    trailing_sep: str
    prev_jp_context: str


@dataclasses.dataclass(frozen=True)
class ChunkGlossaryPlan:
    """Resolved per-chunk glossary entries and QC whitelist spans."""

    effective_entries: List[GlossaryEntry]
    manual_entries: List[GlossaryEntry]
    auto_entries: List[GlossaryEntry]
    protected_spans: List[str]


# Kinship & role suffixes that can also attach directly after a character name
_ATTACHABLE_KINSHIP_SUFFIXES: Tuple[str, ...] = (
    "お姉さま",
    "お姉様",
    "お姉ちゃん",
    "お姉さん",
    "姉さま",
    "姉様",
    "姉さん",
    "お兄さま",
    "お兄様",
    "お兄ちゃん",
    "お兄さん",
    "兄さま",
    "兄様",
    "兄さん",
    "お嬢さま",
    "お嬢様",
    "殿下",
)

_ALL_ATTACHABLE_SUFFIXES: Tuple[str, ...] = tuple(
    sorted(
        set(JP_HONORIFIC_SUFFIXES) | set(_ATTACHABLE_KINSHIP_SUFFIXES),
        key=lambda s: (-len(s), s),
    )
)

_SUFFIX_ALT = "|".join(re.escape(s) for s in _ALL_ATTACHABLE_SUFFIXES)
_STANDALONE_TITLE_ALT = "|".join(
    re.escape(t) for t in sorted(set(JP_STANDALONE_TITLES), key=lambda s: (-len(s), s))
)

# Negative lookaheads to prevent matching inside ordinary compound words
# e.g., 様子/様々/様式, 氏名/氏素性, 殿堂/殿方
_SUFFIX_COMPOUND_GUARD = (
    r"(?!(?:(?<=様)[子々式相態風])|(?:(?<=氏)[名素姓族])|(?:(?<=殿)[堂方]))"
)

# 1) Kanji name stem (1..6 chars) + honorific suffix
_KANJI_NAME_HONORIFIC_RE = re.compile(
    rf"(?<![一-龥々ヶ])(?P<stem>[一-龥々ヶ]{{1,6}})(?P<suffix>{_SUFFIX_ALT}){_SUFFIX_COMPOUND_GUARD}"
)

# 2) Katakana name stem (2..12 chars) + honorific suffix
_KATAKANA_NAME_HONORIFIC_RE = re.compile(
    rf"(?<![ァ-ヴー・])(?P<stem>[ァ-ヴー・]{{2,12}})(?P<suffix>{_SUFFIX_ALT}){_SUFFIX_COMPOUND_GUARD}"
)

# 3) Boundary-anchored Hiragana name stem (2..6 chars) + honorific suffix
# Matches after line start, whitespace/punctuation, Kanji/Katakana+particle (e.g. 私はことねちゃん / 隣のまりちゃん), or Kanji/Katakana not followed by a particle
_HIRAGANA_NAME_HONORIFIC_RE = re.compile(
    rf"(?:^|(?<=[\s「」『』｢｣（）()、。！？…—・])|(?<=[一-龥々ヶァ-ヴー][はがをにのへともでや])|(?<=[一-龥々ヶァ-ヴー])(?![はがをにのへともでや]))"
    rf"(?P<stem>[ぁ-ん]{{2,6}})(?P<suffix>{_SUFFIX_ALT}){_SUFFIX_COMPOUND_GUARD}"
)

# 4) Standalone Japanese titles / kinship address terms (not preceded by Kanji/Katakana stem)
_STANDALONE_TITLE_RE = re.compile(
    rf"(?<![一-龥々ヶァ-ヴー])(?P<title>{_STANDALONE_TITLE_ALT}){_SUFFIX_COMPOUND_GUARD}"
)

# Common non-person-name Kanji stems that precede 様/さま/さん/氏/先生/先輩 in everyday Japanese
_KANJI_NON_NAME_STEMS: Set[str] = {
    "皆様",
    "皆々",
    "皆",
    "お客様",
    "お客",
    "客",
    "お疲れ",
    "疲れ",
    "ご苦労",
    "苦労",
    "ご馳走",
    "馳走",
    "お陰",
    "陰",
    "お母",
    "母",
    "お父",
    "父",
    "神",
    "仏",
    "王",
    "女王",
    "王子",
    "王女",
    "姫",
    "殿",
    "奥",
    "旦那",
    "ご主人",
    "主人",
    "人",
    "俺",
    "彼",      # 彼氏
    "有",      # 有様
    "逆",      # 逆さま
    "真っ逆",
    "不",      # 不様
    "無",      # 無様
    "左",      # 左様
    "斯",      # 斯様
    "紋",      # 紋様
    "模",      # 模様
    "同",      # 同様
    "仕",      # 仕様
    "異",      # 異様
    "多",      # 多様
    "一",      # 一様
    "文",      # 文様
    "貴",
    "誰",
    "何",
    "医者",
    "店員",
    "駅員",
    "運転手",
    "相手",
    "生徒",
    "学生",
    "変態",
    "馬鹿",
}

# Classical / colloquial negative verb stems ending with `-さん` (e.g. 許さん, 逃さん, 渡さん)
_NEGATIVE_VERB_SAN_STEMS: Set[str] = {
    "許",
    "逃",
    "渡",
    "殺",
    "帰",
    "通",
    "出",
    "離",
    "動",
    "外",
    "壊",
    "隠",
    "残",
    "流",
    "落",
    "忘",
    "消",
    "見",
    "知",
    "言",
    "聞",
    "行",
    "来",
    "寝",
    "死",
    "泣",
    "笑",
    "負",
    "勝",
    "買",
    "売",
    "貸",
    "借",
    "赦",
    "見逃",
    "手放",
    "思い通りにはさ",
}

_PREFIXED_KANJI_NON_NAMES: Tuple[str, ...] = (
    "お疲れ",
    "ご苦労",
    "ご馳走",
    "お陰",
    "お母",
    "お父",
    "お客",
    "ご主人",
    "お医者",
    "真っ逆",
)

_KATAKANA_NON_NAME_STEMS: Set[str] = {
    "オタク",
    "スタッフ",
    "キャスト",
    "ゲスト",
    "ファン",
    "メンバー",
    "ユーザー",
    "メーカー",
    "リーダー",
    "マスター",
    "オーナー",
}

_HIRAGANA_NON_NAME_STEMS: Set[str] = {
    "たく",  # たくさん
    "みな",  # みなさん / みなさま
    "おつかれ",  # おつかれさま
    "ごちそう",  # ごちそうさま
    "ごくろう",  # ごくろうさま
    "おかげ",  # おかげさま
    "さか",  # さかさま
    "あり",  # ありさま
    "ぶ",    # ぶざま
    "ゆる",  # ゆるさん
    "のが",  # のがさん
    "わた",  # わたさん
    "わたし",
    "あたし",
    "あなた",
    "あんた",
    "かのじょ",
    "みんな",
    "だれか",
    "なにか",
    "どこか",
    "そのまま",
    "このまま",
    "あんな",
    "こんな",
    "そんな",
    "どんな",
    "おにい",
    "おねえ",
    "おかあ",
    "おとう",
    "おじい",
    "おばあ",
    "おじ",
    "おば",
    "かみ",
    "おう",
    "ひめ",
    "おく",
    "だんな",
    "たがい",
    "でも",
    "もう",
    "ただ",
    "いま",
    "すぐ",
    "まだ",
    "また",
    "もし",
    "ねえ",
    "なあ",
    "あの",
    "その",
    "この",
    "どの",
    "かの",
    "ある",
    "わが",
    "うち",
    "ぼく",
    "おれ",
    "きみ",
    "かれ",
    "だれ",
    "なに",
    "どこ",
    "ここ",
    "そこ",
    "いつ",
    "なぜ",
    "どう",
    "さて",
    "では",
    "なら",
    "ほら",
    "さあ",
    "ええ",
    "うん",
    "いや",
    "まあ",
    "ふと",
    "まず",
    "なお",
    "ゆえ",
    "かく",
}

# Unambiguous multi-character grammatical prefixes that can cling to a hiragana name before an honorific
# (e.g. そんなことちゃん, それではことちゃん, 弁明することちゃん, 受けたことちゃん).
_HIRAGANA_GRAMMATICAL_PREFIXES: Tuple[str, ...] = (
    "それでは",
    "そのまま",
    "このまま",
    "こんなに",
    "そんなに",
    "あんなに",
    "どんなに",
    "やっぱり",
    "やはり",
    "そんな",
    "こんな",
    "あんな",
    "どんな",
    "きっと",
    "たぶん",
    "ある",
    "する",
    "した",
    "けた",
    "った",
    "てた",
    "いた",
    "えた",
    "めて",
    "みて",
    "して",
    "って",
    "への",
    "から",
    "まで",
    "より",
    "だけ",
    "しか",
    "でも",
)

# Single-char particles/okurigana stripped ONLY when the remainder already appears as a clean stem or follows Kanji okurigana
_HIRAGANA_SINGLE_PREFIX_CHARS: Set[str] = {
    "と",
    "び",
    "な",
    "の",
    "に",
    "を",
    "は",
    "が",
    "へ",
    "で",
    "や",
    "も",
}

# High-frequency everyday hiragana nouns that may be kept WITH an honorific (e.g. ことちゃん)
# but MUST NOT be propagated or dual-locked as bare stems (which would corrupt everyday こと / 藤田ことね).
_HIRAGANA_COMMON_NOUN_NO_BARE_LOCK: Set[str] = {
    "こと",
    "もの",
    "ひと",
    "とき",
    "とこ",
    "ところ",
    "ため",
    "わけ",
    "はず",
    "ほう",
    "まま",
    "うち",
    "あと",
    "まえ",
    "なか",
    "そと",
    "うえ",
    "した",
    "ここ",
    "そこ",
    "これ",
    "それ",
    "あれ",
    "どれ",
}


def parse_glossary(raw_glossary: str, source: str = "manual") -> List[GlossaryEntry]:
    """Parse glossary lines (`原文=译文=备注`, `#` comments ignored, `src->dst #note` also supported)."""
    if not raw_glossary or not raw_glossary.strip():
        return []
    entries: List[GlossaryEntry] = []
    seen: Set[str] = set()
    for raw_line in raw_glossary.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        src, dst, note = "", "", ""
        if "=" in line:
            parts = line.split("=", 2)
            if len(parts) >= 2:
                src = parts[0].strip()
                dst = parts[1].strip()
                note = parts[2].strip() if len(parts) >= 3 else ""
        elif "->" in line:
            left, right = line.split("->", 1)
            src = left.strip()
            if "#" in right:
                dst_part, note_part = right.split("#", 1)
                dst = dst_part.strip()
                note = note_part.strip()
            else:
                dst = right.strip()
        if src and dst and src not in seen:
            seen.add(src)
            entries.append(GlossaryEntry(src=src, dst=dst, note=note, source=source))

    entries.sort(key=lambda item: (-len(item.src), item.src))
    return entries


def format_glossary_entries(entries: Sequence[GlossaryEntry]) -> str:
    """Format GlossaryEntry list into canonical `原文=译文=备注` text."""
    lines: List[str] = []
    for entry in entries:
        if not entry.src or not entry.dst:
            continue
        if entry.note:
            lines.append(f"{entry.src}={entry.dst}={entry.note}")
        else:
            lines.append(f"{entry.src}={entry.dst}")
    return "\n".join(lines)


def build_jp_name_lock_entries(
    raw_names_text: str,
    note: str = "日文原名锁定",
) -> List[GlossaryEntry]:
    """Convert pasted list of Japanese character names into `原名=原名` lock entries."""
    if not raw_names_text or not raw_names_text.strip():
        return []
    entries: List[GlossaryEntry] = []
    seen: Set[str] = set()
    for raw_line in raw_names_text.splitlines():
        cleaned_line = raw_line.strip()
        if not cleaned_line or cleaned_line.startswith("#"):
            continue
        # Strip explicit list bullets (`- `, `* `, `1. `, `2) `) without stripping names like `2B` or `18号`
        cleaned_line = re.sub(r"^(?:[-*•・]+\s*|\d+[.)、]\s+)", "", cleaned_line).strip()
        if "=" in cleaned_line:
            parsed = parse_glossary(cleaned_line, source="manual")
            for item in parsed:
                if item.src not in seen:
                    seen.add(item.src)
                    entries.append(item)
            continue
        parts = [p.strip() for p in re.split(r"[、,，/／]+", cleaned_line) if p.strip()]
        for name in parts:
            if name not in seen:
                seen.add(name)
                entries.append(GlossaryEntry(src=name, dst=name, note=note, source="manual"))
    entries.sort(key=lambda item: (-len(item.src), item.src))
    return entries


def merge_glossaries(*entry_groups: Sequence[GlossaryEntry]) -> List[GlossaryEntry]:
    """Merge multiple glossary sequences; earlier groups have strictly higher priority on `src`."""
    merged: List[GlossaryEntry] = []
    seen: Set[str] = set()
    for group in entry_groups:
        for entry in group:
            if entry.src and entry.dst and entry.src not in seen:
                seen.add(entry.src)
                merged.append(entry)
    merged.sort(key=lambda item: (-len(item.src), item.src))
    return merged


_STUTTER_PUNCT_CLASS = r"[、,…・っッー—―\s]"
_STUTTER_SEP_PATTERN = rf"{_STUTTER_PUNCT_CLASS}{{0,3}}"
_STUTTER_PREFIX_SEP_PATTERN = rf"{_STUTTER_PUNCT_CLASS}{{1,3}}"


def _iter_stutter_matches(chunk_text: str, src: str) -> List[re.Match[str]]:
    """Return compact regex matches where `src` appears with Japanese hesitation/stutter punctuation.

    Also captures up to two boundary-anchored leading first-char stutter repetitions
    (e.g. `こ、こと、ちゃん` or `こ、こ、ことちゃん` for `ことちゃん`) without eating into
    preceding words like `そこ、ことちゃん`.
    """
    if not src or len(src) < 2 or len(src) > 16:
        return []
    if not any(ord(ch) > 127 for ch in src):
        return []
    body = _STUTTER_SEP_PATTERN.join(re.escape(ch) for ch in src)
    prefix = (
        rf"(?:(?<![ぁ-んァ-ヴー一-龥々ヶ]){re.escape(src[0])}"
        rf"{_STUTTER_PREFIX_SEP_PATTERN}){{1,2}}"
    )
    pattern = rf"(?:{prefix})?{body}"
    max_span = len(src) + 8
    matches: List[re.Match[str]] = []
    for match in re.finditer(pattern, chunk_text):
        # Keep matched span compact so unrelated text never bridges across a long gap
        if (match.end() - match.start()) <= max_span:
            matches.append(match)
    return matches


def _find_stutter_match(chunk_text: str, src: str) -> Optional[re.Match[str]]:
    """Return first compact regex match if `src` appears with Japanese hesitation/stutter punctuation."""
    matches = _iter_stutter_matches(chunk_text, src)
    return matches[0] if matches else None


def _allow_stutter_masking_for_entry(entry: GlossaryEntry) -> bool:
    """Allow stutter placeholder masking for manual/work terms and full auto-locked honorific names."""
    if entry.source != "auto":
        return True
    return len(entry.src) >= 4 and entry.src.endswith(_ALL_ATTACHABLE_SUFFIXES)


def _matches_with_stutter(chunk_text: str, src: str) -> bool:
    """Allow Japanese hesitation/stutter punctuation between characters of a manual glossary term."""
    return _find_stutter_match(chunk_text, src) is not None


def match_glossary_for_chunk(
    chunk_text: str,
    entries: Sequence[GlossaryEntry],
    *,
    allow_stutter: bool = False,
) -> List[GlossaryEntry]:
    """Return glossary entries whose `src` occurs in `chunk_text`, longest `src` first.

    When `allow_stutter=True`, manual/work entries also match Japanese hesitation/stutter
    variants (e.g. `こ、こと、ちゃん` matching `ことちゃん`) purely to trigger prompt injection.
    """
    if not entries or not chunk_text:
        return []
    matched: List[GlossaryEntry] = []
    for entry in entries:
        if entry.src in chunk_text:
            matched.append(entry)
        elif allow_stutter and entry.source != "auto" and _matches_with_stutter(chunk_text, entry.src):
            matched.append(entry)
    matched.sort(key=lambda item: (-len(item.src), item.src))
    return matched


def _extract_jp_name_honorific_occurrences(
    chunk_text: str,
) -> List[Tuple[int, int, str, str, str]]:
    """Extract all non-overlapping `(start, end, full_match, stem, suffix)` occurrences in `chunk_text`."""
    if not chunk_text:
        return []

    spans_taken: List[Tuple[int, int]] = []
    results: List[Tuple[int, int, str, str, str]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in spans_taken)

    def _record(start: int, end: int, full: str, stem: str, suffix: str) -> None:
        if not _overlaps(start, end):
            spans_taken.append((start, end))
            results.append((start, end, full, stem, suffix))

    # 1. Kanji stems + honorifics
    for m in _KANJI_NAME_HONORIFIC_RE.finditer(chunk_text):
        stem = m.group("stem")
        suffix = m.group("suffix")
        start, end = m.span()
        if stem in _KANJI_NON_NAME_STEMS:
            continue
        if suffix == "さん" and stem in _NEGATIVE_VERB_SAN_STEMS:
            continue
        prefix_start = max(0, start - 2)
        prefixed_stem = chunk_text[prefix_start : start + len(stem)]
        if any(prefixed_stem.endswith(bad) for bad in _PREFIXED_KANJI_NON_NAMES):
            continue
        if stem in ("姉", "兄", "嬢") and start > 0 and chunk_text[start - 1] == "お":
            continue
        _record(start, end, stem + suffix, stem, suffix)

    # 2. Katakana stems + honorifics
    for m in _KATAKANA_NAME_HONORIFIC_RE.finditer(chunk_text):
        stem = m.group("stem")
        suffix = m.group("suffix")
        start, end = m.span()
        if stem in _KATAKANA_NON_NAME_STEMS:
            continue
        _record(start, end, stem + suffix, stem, suffix)

    # 3. Boundary-anchored Hiragana stems + honorifics (with prefix noise stripping)
    raw_hiragana_matches: List[Tuple[int, int, str, str, bool]] = []
    clean_hiragana_stems: Set[str] = set()
    for m in _HIRAGANA_NAME_HONORIFIC_RE.finditer(chunk_text):
        stem = m.group("stem")
        suffix = m.group("suffix")
        start, end = m.span("stem")[0], m.span("suffix")[1]
        had_prefix_strip = False
        # Strip unambiguous multi-char grammatical prefixes (longest-first) while keeping stem len >= 2
        changed = True
        while changed:
            changed = False
            for pref in _HIRAGANA_GRAMMATICAL_PREFIXES:
                if stem.startswith(pref) and len(stem) - len(pref) >= 2:
                    stem = stem[len(pref) :]
                    start += len(pref)
                    had_prefix_strip = True
                    changed = True
                    break
        if stem in _HIRAGANA_NON_NAME_STEMS:
            continue
        # Record whether this occurrence began cleanly at punctuation/whitespace/line-start
        at_clean_boundary = (
            start == 0
            or chunk_text[start - 1] in " \t\r\n「」『』（）()、。！？…—・｢｣"
        )
        if at_clean_boundary and not had_prefix_strip and len(stem) >= 2:
            clean_hiragana_stems.add(stem)
        raw_hiragana_matches.append((start, end, stem, suffix, at_clean_boundary))

    for start, end, stem, suffix, _ in raw_hiragana_matches:
        # Strip single leading particle/okurigana ONLY if backed by Kanji okurigana (e.g. 再びことちゃん)
        # or an already-observed clean stem in the same text (e.g. とことちゃん / なことちゃん -> ことちゃん).
        if len(stem) >= 3 and stem[0] in _HIRAGANA_SINGLE_PREFIX_CHARS:
            tail = stem[1:]
            preceded_by_kanji = start > 0 and bool(re.match(r"[一-龥々ヶ]", chunk_text[start - 1]))
            quote_particle_to = (
                stem[0] == "と"
                and start > 0
                and chunk_text[start - 1] in "。」』｣！？…"
            )
            if (
                tail in clean_hiragana_stems
                or quote_particle_to
                or (preceded_by_kanji and stem[0] in ("び", "な", "と"))
            ):
                stem = tail
                start += 1
        if stem in _HIRAGANA_NON_NAME_STEMS:
            continue
        _record(start, end, stem + suffix, stem, suffix)

    # 4. Standalone titles / kinship address terms when not preceded by a character name
    for m in _STANDALONE_TITLE_RE.finditer(chunk_text):
        title = m.group("title")
        start, end = m.span()
        if start > 0 and re.match(r"[一-龥々ヶァ-ヴー]", chunk_text[start - 1]):
            continue
        _record(start, end, title, "", title)

    results.sort(key=lambda item: item[0])
    return results


def extract_jp_name_honorific_candidates(chunk_text: str) -> List[Tuple[str, str, str]]:
    """Extract deduplicated `(full_match, stem, suffix)` candidates in appearance order."""
    occurrences = _extract_jp_name_honorific_occurrences(chunk_text)
    deduped: List[Tuple[str, str, str]] = []
    seen_full: Set[str] = set()
    for _, _, full, stem, suffix in occurrences:
        if full not in seen_full:
            seen_full.add(full)
            deduped.append((full, stem, suffix))
    return deduped


def discover_document_name_locks(
    full_text: str,
    manual_entries: Sequence[GlossaryEntry] = (),
    naming_policy: NamingPolicy | str = DEFAULT_NAMING_POLICY,
) -> List[GlossaryEntry]:
    """Scan full document/chapter to propagate bare name stems (len>=2) seen with honorifics across all chunks."""
    policy = parse_naming_policy(naming_policy)
    if not full_text or policy not in (
        NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS,
        NamingPolicy.KEEP_JP_NAMES_ONLY,
    ):
        return []

    manual_src_set = {entry.src for entry in manual_entries if entry.source != "auto" and entry.src}
    discovered: dict[str, GlossaryEntry] = {}
    for _, _, _, stem, _ in _extract_jp_name_honorific_occurrences(full_text):
        if (
            len(stem) >= 2
            and stem not in manual_src_set
            and stem not in _HIRAGANA_COMMON_NOUN_NO_BARE_LOCK
        ):
            discovered.setdefault(
                stem,
                GlossaryEntry(
                    src=stem,
                    dst=stem,
                    note="",
                    source="auto",
                ),
            )
    return sorted(discovered.values(), key=lambda item: (-len(item.src), item.src))


_PIXIV_TAG_RE = re.compile(
    r"[#＃]([一-龥々ヶァ-ヴーぁ-ん]{2,8})(?=[\s#＃、,，。/／()（）\[\]【】]|$)"
)
_PIXIV_NON_NAME_TAG_SUBSTRINGS: Tuple[str, ...] = (
    "小説",
    "百合",
    "同人",
    "創作",
    "学園",
    "アイドル",
    "マスター",
    "学マス",
    "短編",
    "長編",
    "中編",
    "連載",
    "完結",
    "エロ",
    "恋愛",
    "純愛",
    "日常",
    "オリジナル",
    "二次",
    "漫画",
    "イラスト",
    "注意",
    "閲覧",
    "女体化",
    "微エロ",
    "裏",
    "夢",
    "主",
    "セックス",
    "レズ",
    "R18",
    "R-18",
    "官能",
)
_KATAKANA_TOKEN_RE = re.compile(r"(?<![ァ-ヴー・])[ァ-ヴー]{2,8}(?![ァ-ヴー・])")
_KATAKANA_CANDIDATE_STOPWORDS: Set[str] = {
    "ベッド",
    "パンツ",
    "スカート",
    "シャツ",
    "ブラ",
    "ブラジャー",
    "スマホ",
    "ドア",
    "シャワー",
    "タオル",
    "トイレ",
    "テーブル",
    "ソファー",
    "ソファ",
    "カーテン",
    "クッション",
    "ポケット",
    "ボタン",
    "リボン",
    "ピアス",
    "メイク",
    "メッセージ",
    "アプリ",
    "カメラ",
    "テレビ",
    "エアコン",
    "エレベーター",
    "マンション",
    "アパート",
    "コンビニ",
    "カフェ",
    "レストラン",
    "ホテル",
    "クラス",
    "グループ",
    "メンバー",
    "ライブ",
    "レッスン",
    "ステージ",
    "アイドル",
    "ファン",
    "コメント",
    "サイズ",
    "タイプ",
    "タイミング",
    "バランス",
    "ペース",
    "リズム",
    "イメージ",
    "テンション",
    "リアクション",
    "ピンク",
    "ミルク",
    "キス",
    "ハグ",
    "ドキドキ",
    "ワクワク",
    "ニコニコ",
    "ニヤニヤ",
    "ソワソワ",
    "モジモジ",
    "ジロジロ",
    "チラチラ",
    "ビクビク",
    "ブルブル",
    "フラフラ",
    "クラクラ",
    "ボロボロ",
    "ペロペロ",
    "ハァハァ",
    "ゼェゼェ",
    "ゴクン",
    "ドクン",
    "ピクン",
    "ビクン",
}


def extract_candidate_glossary_entries(
    full_text: str,
    existing_entries: Sequence[GlossaryEntry] = (),
    *,
    max_candidates: int = 24,
) -> List[GlossaryEntry]:
    """Deterministically scan a Japanese document for candidate character names & honorifics.

    Extracts:
    1) Pixiv/fanfic `#tag` character names (e.g. `#藤田ことね`, `#秦谷美鈴`)
    2) Frequent `name + honorific` expressions (e.g. `ことちゃん`, `姫崎先輩`) and clean bare stems
    3) Frequent Katakana proper nouns (`count >= 3`)

    Skips entries already present in `existing_entries` and returns ready-to-edit `GlossaryEntry` items.
    """
    if not full_text or not full_text.strip():
        return []

    existing_srcs = {e.src for e in existing_entries if e.src}
    candidates: List[GlossaryEntry] = []
    seen: Set[str] = set(existing_srcs)

    def _add(src: str, note: str) -> None:
        if len(candidates) >= max_candidates:
            return
        cleaned = (src or "").strip()
        if not cleaned or cleaned in seen:
            return
        seen.add(cleaned)
        candidates.append(GlossaryEntry(src=cleaned, dst=cleaned, note=note, source="manual"))

    # 1. Pixiv / header `#tag` character names (scan top section first, plus any tag lines)
    for m in _PIXIV_TAG_RE.finditer(full_text[:3000]):
        tag = m.group(1)
        if any(bad in tag for bad in _PIXIV_NON_NAME_TAG_SUBSTRINGS):
            continue
        if tag in _HIRAGANA_NON_NAME_STEMS or tag in _KANJI_NON_NAME_STEMS:
            continue
        if tag in _KATAKANA_CANDIDATE_STOPWORDS or tag in _KATAKANA_NON_NAME_STEMS:
            continue
        _add(tag, "标签人名")

    # 2. Honorific full matches & bare stems ranked by frequency
    full_counts: dict[str, int] = {}
    stem_counts: dict[str, int] = {}
    for _, _, full, stem, _ in _extract_jp_name_honorific_occurrences(full_text):
        if stem:
            full_counts[full] = full_counts.get(full, 0) + 1
            if len(stem) >= 2 and stem not in _HIRAGANA_COMMON_NOUN_NO_BARE_LOCK:
                stem_counts[stem] = stem_counts.get(stem, 0) + 1

    for full, _ in sorted(full_counts.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0])):
        _add(full, _infer_placeholder_semantic_note(full))

    for stem, count in sorted(stem_counts.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0])):
        if count >= 2:
            _add(stem, "人名")

    # 3. High-frequency Katakana proper nouns
    kata_counts: dict[str, int] = {}
    for m in _KATAKANA_TOKEN_RE.finditer(full_text):
        tok = m.group(0)
        if tok.endswith("ッ") or tok in _KATAKANA_NON_NAME_STEMS or tok in _KATAKANA_CANDIDATE_STOPWORDS:
            continue
        kata_counts[tok] = kata_counts.get(tok, 0) + 1

    for tok, count in sorted(kata_counts.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0])):
        if count >= 3:
            _add(tok, "高频片假名")

    return candidates


def format_glossary_entries(entries: Sequence[GlossaryEntry]) -> str:
    """Serialize `GlossaryEntry` items to `src=dst=note` lines."""
    lines: List[str] = []
    for entry in entries:
        if not entry.src or not entry.dst:
            continue
        if entry.note:
            lines.append(f"{entry.src}={entry.dst}={entry.note}")
        else:
            lines.append(f"{entry.src}={entry.dst}")
    return "\n".join(lines)


def resolve_chunk_glossary(
    chunk_text: str,
    manual_entries: Sequence[GlossaryEntry],
    naming_policy: NamingPolicy | str = DEFAULT_NAMING_POLICY,
) -> ChunkGlossaryPlan:
    """Build per-chunk glossary & QC whitelist using exact character-offset manual priority:
    `Manual/Work Glossary > NamingPolicy Auto-Lock > Model Default`.
    """
    policy = parse_naming_policy(naming_policy)
    incoming_manual = [entry for entry in manual_entries if entry.source != "auto"]
    incoming_auto = [entry for entry in manual_entries if entry.source == "auto"]

    matched_manual = match_glossary_for_chunk(
        chunk_text,
        incoming_manual,
        allow_stutter=True,
    )
    manual_src_set = {entry.src for entry in matched_manual}

    # Compute exact character intervals `[m_start, m_end)` covered by matched manual terms
    manual_intervals: List[Tuple[int, int]] = []
    for entry in matched_manual:
        for m in re.finditer(re.escape(entry.src), chunk_text):
            manual_intervals.append(m.span())

    def _interval_covered(start: int, end: int) -> bool:
        if start >= end:
            return True
        # Covered if any manual match overlaps `[start, end)`
        return any(not (end <= ms or start >= me) for ms, me in manual_intervals)

    def _can_emit_auto(src_token: str) -> bool:
        return bool(src_token) and (src_token not in manual_src_set)

    auto_map: dict[str, GlossaryEntry] = {}

    if policy in (
        NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS,
        NamingPolicy.KEEP_JP_NAMES_ONLY,
    ):
        # Include document-level auto-discovered bare name stems that appear uncovered in this chunk
        for auto_entry in match_glossary_for_chunk(chunk_text, incoming_auto):
            if not _can_emit_auto(auto_entry.src):
                continue
            has_uncovered = any(
                not _interval_covered(m.start(), m.end())
                for m in re.finditer(re.escape(auto_entry.src), chunk_text)
            )
            if has_uncovered:
                auto_map.setdefault(auto_entry.src, auto_entry)

        occurrences = _extract_jp_name_honorific_occurrences(chunk_text)
        for start, end, full_match, stem, suffix in occurrences:
            stem_end = start + len(stem)
            stem_covered = _interval_covered(start, stem_end) if stem else True
            suffix_covered = _interval_covered(stem_end, end) if suffix else True

            if stem_covered and suffix_covered:
                continue

            if policy == NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS:
                if stem:
                    if not stem_covered and not suffix_covered:
                        if _can_emit_auto(full_match):
                            auto_map.setdefault(
                                full_match,
                                GlossaryEntry(
                                    src=full_match,
                                    dst=full_match,
                                    note="",
                                    source="auto",
                                ),
                            )
                        # Dual-lock bare stem (len>=2) so bare mentions in the same chunk stay untranslated,
                        # except high-frequency everyday hiragana nouns like こと/もの/ひと.
                        if (
                            len(stem) >= 2
                            and stem not in _HIRAGANA_COMMON_NOUN_NO_BARE_LOCK
                            and _can_emit_auto(stem)
                        ):
                            auto_map.setdefault(
                                stem,
                                GlossaryEntry(
                                    src=stem,
                                    dst=stem,
                                    note="",
                                    source="auto",
                                ),
                            )
                    elif not stem_covered and suffix_covered:
                        if _can_emit_auto(stem):
                            auto_map.setdefault(
                                stem,
                                GlossaryEntry(
                                    src=stem,
                                    dst=stem,
                                    note="",
                                    source="auto",
                                ),
                            )
                    elif stem_covered and not suffix_covered:
                        if _can_emit_auto(suffix):
                            auto_map.setdefault(
                                suffix,
                                GlossaryEntry(
                                    src=suffix,
                                    dst=suffix,
                                    note="",
                                    source="auto",
                                ),
                            )
                else:
                    if not suffix_covered and _can_emit_auto(suffix):
                        auto_map.setdefault(
                            suffix,
                            GlossaryEntry(
                                src=suffix,
                                dst=suffix,
                                note="",
                                source="auto",
                            ),
                        )

            elif policy == NamingPolicy.KEEP_JP_NAMES_ONLY:
                if stem and not stem_covered and _can_emit_auto(stem):
                    auto_map.setdefault(
                        stem,
                        GlossaryEntry(
                            src=stem,
                            dst=stem,
                            note="",
                            source="auto",
                        ),
                    )

    auto_entries = sorted(auto_map.values(), key=lambda item: (-len(item.src), item.src))
    effective_entries = merge_glossaries(matched_manual, auto_entries)

    # Build QC whitelist spans:
    # 1) All matched manual target terms (`dst`)
    # 2) All auto-locked Japanese name/title spans (`dst`)
    # 3) Any honorific suffix/title that has at least one uncovered occurrence in `chunk_text`
    protected_set: Set[str] = set()
    for entry in matched_manual:
        if entry.dst:
            protected_set.add(entry.dst)
    for entry in auto_entries:
        if entry.dst:
            protected_set.add(entry.dst)

    if policy == NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS and chunk_text:
        for token in (*JP_STANDALONE_TITLES, *_ALL_ATTACHABLE_SUFFIXES):
            for m in re.finditer(re.escape(token), chunk_text):
                if not _interval_covered(m.start(), m.end()):
                    protected_set.add(token)
                    break

    protected_spans = sorted(protected_set, key=lambda s: (-len(s), s))
    return ChunkGlossaryPlan(
        effective_entries=effective_entries,
        manual_entries=matched_manual,
        auto_entries=auto_entries,
        protected_spans=protected_spans,
    )


_FULLWIDTH_ASCII_TRANS = str.maketrans(
    "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ"
    "ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ"
    "０１２３４５６７８９",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
)


def _infer_placeholder_semantic_note(original_jp: str, explicit_note: str = "") -> str:
    """Infer concise relationship/role note for masked JP names/titles so LLM keeps natural tone."""
    cleaned_explicit = (explicit_note or "").strip()
    if cleaned_explicit and cleaned_explicit not in (
        "保留日文原名与称呼",
        "保留日文原名",
        "保留日文原称呼",
        "日文原名锁定",
    ):
        return cleaned_explicit

    if any(k in original_jp for k in ("お姉さま", "お姉様", "お姉ちゃん", "お姉さん", "姉さま", "姉様", "姉さん")):
        return "姐姐敬称"
    if any(k in original_jp for k in ("お兄さま", "お兄様", "お兄ちゃん", "お兄さん", "兄さま", "兄様", "兄さん")):
        return "哥哥敬称"
    if any(k in original_jp for k in ("先輩", "せんぱい")):
        return "前辈"
    if any(k in original_jp for k in ("先生", "せんせい")):
        return "老师"
    if original_jp.endswith("ちゃん"):
        return "女性人名，亲密称呼"
    if original_jp.endswith(("様", "さま", "お嬢さま", "お嬢様", "殿下", "殿")):
        return "敬称"
    if original_jp.endswith("さん"):
        return "人名，礼貌称呼"
    if original_jp.endswith("くん"):
        return "人名，亲近称呼"
    return "人名"


def apply_identity_placeholders(
    chunk_text: str,
    entries: Sequence[GlossaryEntry],
) -> Tuple[str, List[GlossaryEntry], List[Tuple[str, str]]]:
    """Replace `src == dst` non-ASCII locked JP names/honorifics with collision-free ASCII tokens (N01, N02...).

    Prevents JP->ZH models (especially Sakura v1.0) from forcibly translating or mutating locked Japanese names,
    while attaching semantic relationship notes so surrounding tone and pronouns remain natural.
    Returns `(masked_chunk_text, rewritten_glossary, placeholder_pairs)` where `placeholder_pairs` is `[(token, orig)]`.
    """
    if not chunk_text or not entries:
        return chunk_text, list(entries), []

    identity_entries: List[GlossaryEntry] = []
    other_entries: List[GlossaryEntry] = []
    for entry in entries:
        is_identity_non_ascii = (
            bool(entry.src)
            and entry.src == entry.dst
            and any(ord(ch) > 127 for ch in entry.src)
        )
        if is_identity_non_ascii:
            identity_entries.append(entry)
        else:
            other_entries.append(entry)

    if not identity_entries:
        return chunk_text, list(entries), []

    identity_entries.sort(key=lambda item: (-len(item.src), item.src))
    working_text = chunk_text
    placeholder_pairs: List[Tuple[str, str]] = []
    rewritten_glossary: List[GlossaryEntry] = list(other_entries)
    counter = 1

    def _next_token() -> str:
        nonlocal counter
        while True:
            tok = f"N{counter:02d}"
            counter += 1
            if tok not in working_text and tok not in chunk_text:
                return tok

    for entry in identity_entries:
        semantic_note = _infer_placeholder_semantic_note(entry.src, entry.note)

        # 1) Mask stuttered variants FIRST (e.g. `こ、こと、ちゃん` / `こ、ことちゃん`) so exact
        #    replacement never leaves a stray leading `こ、` outside the placeholder, and restore
        #    each stuttered surface form verbatim after translation.
        if _allow_stutter_masking_for_entry(entry):
            stutter_surfaces: List[str] = []
            seen_surfaces: Set[str] = set()
            for m in _iter_stutter_matches(working_text, entry.src):
                surface = m.group(0)
                if surface != entry.src and surface not in seen_surfaces:
                    seen_surfaces.add(surface)
                    stutter_surfaces.append(surface)
            stutter_surfaces.sort(key=lambda s: (-len(s), s))
            for surface in stutter_surfaces:
                if surface not in working_text:
                    continue
                token = _next_token()
                working_text = working_text.replace(surface, token)
                placeholder_pairs.append((token, surface))
                rewritten_glossary.append(
                    GlossaryEntry(
                        src=token,
                        dst=token,
                        note=semantic_note,
                        source=entry.source,
                    )
                )

        # 2) Mask all remaining exact occurrences of `entry.src`.
        if entry.src not in working_text:
            continue
        token = _next_token()
        working_text = working_text.replace(entry.src, token)
        placeholder_pairs.append((token, entry.src))
        rewritten_glossary.append(
            GlossaryEntry(
                src=token,
                dst=token,
                note=semantic_note,
                source=entry.source,
            )
        )

    return working_text, rewritten_glossary, placeholder_pairs


def restore_identity_placeholders(
    translated_text: str,
    placeholder_pairs: Sequence[Tuple[str, str]],
) -> Tuple[str, List[str]]:
    """Restore ASCII placeholders back to verbatim Japanese originals and report any missing tokens."""
    if not translated_text or not placeholder_pairs:
        return translated_text, []

    restored = translated_text
    missing: List[str] = []
    for token, original in placeholder_pairs:
        # Match ASCII `N01` as well as accidental fullwidth `Ｎ０１`
        fw_token = token.translate(
            str.maketrans(
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ０１２３４５６７８９",
            )
        )
        if token in restored:
            restored = restored.replace(token, original)
        elif fw_token in restored:
            restored = restored.replace(fw_token, original)
        elif original in restored:
            # Model or custom responder already preserved original verbatim
            continue
        else:
            missing.append(token)
    return restored, missing


def extract_tail_context(text: str, max_chars: int = 150) -> str:
    """Extract clean trailing context aligned to sentence/newline boundary."""
    cleaned = (text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    tail = cleaned[-max_chars:]
    for sep in ("\n", "。", "！", "？", "」", "』"):
        pos = tail.find(sep)
        if 0 <= pos < len(tail) // 2:
            candidate = tail[pos + 1 :].lstrip()
            if candidate:
                return candidate
    return tail


def _split_oversized_paragraph(para: str, max_chars: int) -> List[str]:
    """Split oversized single paragraph safely along Japanese sentence & quote boundaries."""
    if len(para) <= max_chars:
        return [para]

    pieces: List[str] = []
    buf: List[str] = []
    depth_kagi = 0   # 「」
    depth_nijuu = 0  # 『』
    soft_min = max(120, int(max_chars * 0.72))
    hard_max = int(max_chars * 1.35)

    i = 0
    n = len(para)
    while i < n:
        ch = para[i]
        buf.append(ch)
        if ch == "「":
            depth_kagi += 1
        elif ch == "」":
            depth_kagi = max(0, depth_kagi - 1)
        elif ch == "『":
            depth_nijuu += 1
        elif ch == "』":
            depth_nijuu = max(0, depth_nijuu - 1)

        cur_len = len(buf)
        next_ch = para[i + 1] if (i + 1) < n else ""
        in_quotes = (depth_kagi + depth_nijuu) > 0

        is_sentence_end = (
            ch in ("。", "！", "？", "」", "』")
            and next_ch not in ("」", "』", "。", "！", "？", "…", "—")
        )
        should_cut = (
            (cur_len >= soft_min and is_sentence_end and not in_quotes)
            or (cur_len >= max_chars and is_sentence_end)
            or (cur_len >= hard_max)
        )
        if should_cut and (i + 1) < n:
            pieces.append("".join(buf))
            buf = []
            depth_kagi = 0
            depth_nijuu = 0
        i += 1

    if buf:
        pieces.append("".join(buf))
    return pieces


def split_japanese_text(raw_text: str, target_max_chars: int = 500) -> List[TextChunk]:
    """Split Japanese prose into ~450-500 char chunks preserving exact paragraph line breaks."""
    normalized = (raw_text or "").replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if not normalized.strip():
        return []

    target_max_chars = max(150, int(target_max_chars))
    soft_limit = max(120, int(target_max_chars * 0.90))

    tokens = re.split(r"(\n+)", normalized)
    units: List[Tuple[str, str]] = []
    idx = 0
    while idx < len(tokens):
        para = tokens[idx]
        sep = tokens[idx + 1] if (idx + 1) < len(tokens) else ""
        idx += 2
        if not para.strip():
            if units and sep:
                prev_p, prev_s = units[-1]
                units[-1] = (prev_p, prev_s + sep)
            continue
        sub_paras = _split_oversized_paragraph(para, target_max_chars)
        for sub_i, sub_p in enumerate(sub_paras):
            sub_sep = sep if sub_i == len(sub_paras) - 1 else ""
            units.append((sub_p, sub_sep))

    packed: List[Tuple[str, str]] = []
    cur_parts: List[str] = []
    cur_len = 0
    last_sep = ""

    for para, sep in units:
        projected = cur_len + (len(last_sep) if cur_parts else 0) + len(para)
        if cur_parts and (projected > target_max_chars or cur_len >= soft_limit):
            packed.append(("".join(cur_parts), last_sep))
            cur_parts = [para]
            cur_len = len(para)
            last_sep = sep
        else:
            if cur_parts:
                cur_parts.append(last_sep)
                cur_len += len(last_sep)
            cur_parts.append(para)
            cur_len += len(para)
            last_sep = sep

    if cur_parts:
        packed.append(("".join(cur_parts), last_sep))

    chunks: List[TextChunk] = []
    prev_text = ""
    for c_idx, (c_text, c_sep) in enumerate(packed):
        prev_ctx = extract_tail_context(prev_text, max_chars=150) if prev_text else ""
        chunks.append(
            TextChunk(
                index=c_idx,
                text=c_text,
                trailing_sep=c_sep,
                prev_jp_context=prev_ctx,
            )
        )
        prev_text = c_text
    return chunks


def reconstruct_chunks_text(items: Iterable[Tuple[str, str]]) -> str:
    """Reassemble `(text, trailing_sep)` pairs losslessly."""
    parts: List[str] = []
    for text, sep in items:
        parts.append(text)
        parts.append(sep)
    return "".join(parts)
