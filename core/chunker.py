"""Lossless Japanese paragraph chunker, glossary matcher, and JP name/honorific auto-locker."""

from __future__ import annotations

import dataclasses
from bisect import bisect_left
import re
import unicodedata
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from core.config import (
    DEFAULT_NAMING_POLICY,
    JP_HONORIFIC_SUFFIXES,
    JP_STANDALONE_TITLES,
    NamingPolicy,
    parse_naming_policy,
)


@dataclasses.dataclass(frozen=True)
class GlossaryEntry:
    """Single glossary mapping entry (`src` -> `dst` with optional `note`, `kind`, and `reading`)."""

    src: str
    dst: str
    note: str = ""
    source: str = "manual"  # "manual" (temp) | "work" (work store) | "auto"
    kind: str = ""          # "" (auto-inferred) | "person" | "address" | "general"
    reading: str = ""       # optional kana reading for Kanji names (e.g. "みすず")

    def __post_init__(self) -> None:
        # All input paths (text, JSON, UI rows) interpret legacy note metadata identically.
        if not self.kind:
            match = _NOTE_KIND_RE.search(self.note)
            if match:
                object.__setattr__(self, "kind", match.group(1).lower())
        if not self.reading:
            match = _NOTE_READING_RE.search(self.note)
            if match:
                object.__setattr__(self, "reading", match.group(1))


@dataclasses.dataclass(frozen=True)
class NameAlias:
    """Document-level character name / nickname alias entry (read-only across concurrent chunks)."""

    surface: str
    reading: str = ""
    evidence: str = "honorific"      # "manual" | "work" | "honorific" | "tag"
    bare_policy: str = "disabled"    # "safe" | "vocative_only" | "disabled"
    canonical_src: str = ""
    note: str = ""


@dataclasses.dataclass(frozen=True)
class DocumentNameRegistry:
    """Frozen document-level name registry separating known names from global bare-stem locks."""

    aliases: Tuple[NameAlias, ...] = ()
    full_names: Tuple[str, ...] = ()
    safe_bare_stems: Tuple[str, ...] = ()
    vocative_stems: Tuple[str, ...] = ()
    reading_map: Dict[str, str] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class ProtectedOccurrence:
    """Single arbitrated character-offset occurrence in `chunk_text`."""

    start: int
    end: int
    surface: str
    canonical: str
    dst: str
    rendered: str
    priority: int          # 3=manual(temp), 2=work, 1=auto
    source: str            # "manual" | "work" | "auto"
    match_kind: str        # "exact" | "stutter" | "vocative"
    stutter_kind: str = "" # "" | "restart" | "mid_repeat" | "pause_only"
    hard_mask: bool = False
    note: str = ""


@dataclasses.dataclass(frozen=True)
class TextChunk:
    """Lossless segment of Japanese text preserving exact trailing line breaks."""

    index: int
    text: str
    trailing_sep: str
    prev_jp_context: str


@dataclasses.dataclass(frozen=True)
class ChunkGlossaryPlan:
    """Resolved per-chunk glossary entries, arbitrated occurrences, and QC whitelist spans."""

    effective_entries: List[GlossaryEntry]
    manual_entries: List[GlossaryEntry]
    auto_entries: List[GlossaryEntry]
    protected_spans: List[str]
    occurrences: List[ProtectedOccurrence] = dataclasses.field(default_factory=list)
    soft_protected_spans: List[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(frozen=True)
class MaskingResult:
    """Interval-based placeholder masking result for a chunk."""

    masked_text: str
    prompt_glossary: List[GlossaryEntry]
    placeholder_pairs: List[Tuple[str, str]]
    expected_counts: Dict[str, int]
    literal_tokens: Tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class RestoreResult:
    """Single-pass placeholder restoration result with integrity counts and restored intervals."""

    text: str
    missing_tokens: List[str]
    extra_tokens: List[str]
    unknown_tokens: List[str]
    restored_spans: List[Tuple[int, int]]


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


_NOTE_KIND_RE = re.compile(r"(?:^|[\s,;，；|])kind\s*[:：=]\s*(person|address|general)\b", re.IGNORECASE)
_NOTE_READING_RE = re.compile(r"(?:^|[\s,;，；|])(?:reading|读音|讀音)\s*[:：=]\s*([ぁ-んァ-ヴー]+)", re.IGNORECASE)


def _glossary_priority(source: str) -> int:
    """Return explicit priority rank: manual(temp)=3 > work=2 > auto=1."""
    if source == "manual":
        return 3
    if source == "work":
        return 2
    if source == "auto":
        return 1
    return 2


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
        arrow_format = "->" in line and ("=" not in line or line.index("->") < line.index("="))
        if "=" in line and not arrow_format:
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
            kind = ""
            reading = ""
            if note:
                km = _NOTE_KIND_RE.search(note)
                if km:
                    kind = km.group(1).lower()
                rm = _NOTE_READING_RE.search(note)
                if rm:
                    reading = rm.group(1).strip()
            entries.append(
                GlossaryEntry(
                    src=src,
                    dst=dst,
                    note=note,
                    source=source,
                    kind=kind,
                    reading=reading,
                )
            )

    entries.sort(key=lambda item: (-len(item.src), item.src))
    return entries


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


_STUTTER_PAUSE_CHARS: Set[str] = set("、,…・､･—― 　\t")
_STUTTER_ELONG_CHARS: Set[str] = set("ぁぃぅぇぉっー")
_STUTTER_HARD_STOP_CHARS: Set[str] = set("。｡！？!?\n\r「」『』｢｣（）()[]【】")
_STUTTER_INTERJECTION_KANA: Set[str] = set("あえおいうん")
_WORD_CHAR_RE = re.compile(r"[ぁ-んァ-ヴー一-龥々ヶｦ-ﾟ]")
_HAS_STUTTER_TRIGGER_RE = re.compile(r"[、,…・—―ぁぃぅぇぉァィゥェォっッー､･ｧ-ｯｰ 　\t]")
_HALFWIDTH_KANA_RE = re.compile(r"[ｦ-ﾟ]")
_KATA_HIRA_TRANS = {code: code - 0x60 for code in range(0x30A1, 0x30F7)}
_KATA_HIRA_TRANS.update({code: unicodedata.normalize("NFKC", chr(code)) for code in range(0xFF61, 0xFF66)})


def _kata_to_hira_char(ch: str) -> str:
    code = ord(ch)
    if 0x30A1 <= code <= 0x30F6:
        return chr(code - 0x60)
    return ch


def _normalize_for_align(text: str) -> str:
    if not _HALFWIDTH_KANA_RE.search(text):
        return text.translate(_KATA_HIRA_TRANS)
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        code = ord(ch)
        if 0xFF61 <= code <= 0xFF9F:
            # Combine halfwidth katakana with trailing voiced/semi-voiced mark if present
            if i + 1 < n and text[i + 1] in ("ﾞ", "ﾟ"):
                norm = unicodedata.normalize("NFKC", text[i : i + 2])
                i += 2
            else:
                norm = unicodedata.normalize("NFKC", ch)
                i += 1
            for nc in norm:
                out.append(_kata_to_hira_char(nc))
        else:
            out.append(_kata_to_hira_char(ch))
            i += 1
    return "".join(out)


def _build_norm_units(text: str) -> List[Tuple[str, int, int]]:
    """Build normalized `(norm_char, orig_start, orig_end)` alignment view without mutating original text."""
    if not _HALFWIDTH_KANA_RE.search(text):
        return [(ch, i, i + 1) for i, ch in enumerate(text.translate(_KATA_HIRA_TRANS))]
    units: List[Tuple[str, int, int]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        code = ord(ch)
        if 0xFF61 <= code <= 0xFF9F:
            if i + 1 < n and text[i + 1] in ("ﾞ", "ﾟ"):
                norm = unicodedata.normalize("NFKC", text[i : i + 2])
                end = i + 2
            else:
                norm = unicodedata.normalize("NFKC", ch)
                end = i + 1
            for nc in norm:
                units.append((_kata_to_hira_char(nc), i, end))
            i = end
        else:
            units.append((_kata_to_hira_char(ch), i, i + 1))
            i += 1
    return units


def _is_clean_left_boundary(text: str, pos: int) -> bool:
    return pos <= 0 or not _WORD_CHAR_RE.match(text[pos - 1])


_VOWEL_KANA = (
    ("ぁ", "あかがさざただなはばぱまやらわぁゃ"),
    ("ぃ", "いきぎしじちぢにひびぴみりゐぃ"),
    ("ぅ", "うくぐすずつづぬふぶぷむゆるゔぅゅ"),
    ("ぇ", "えけげせぜてでねへべぺめれゑぇ"),
    ("ぉ", "おこごそぞとどのほぼぽもよろをぉょ"),
)


def _valid_elongation(ch: str, previous: str) -> bool:
    if ch in ("っ", "ー"):
        return bool(previous) and ("ぁ" <= previous <= "ゖ" or previous == "ー")
    return any(ch == vowel and previous in kana for vowel, kana in _VOWEL_KANA)


def align_stutter_occurrences(
    chunk_text: str,
    alias_surface: str,
    *,
    reading: str = "",
    norm_units: Optional[List[Tuple[str, int, int]]] = None,
    norm_index: Optional[Dict[str, List[int]]] = None,
) -> List[Tuple[int, int, str]]:
    """Bounded replay alignment returning non-exact stutter hits `(orig_start, orig_end, stutter_kind)`.

    Supports:
    - Internal bounded pauses & valid vowel/sokuon elongations (`こと、ちゃん`, `ことちゃぁん`)
    - Bounded prefix or mid-word replay after pauses (`こ、こと、ちゃん`, `ことちゃ、ちゃん`, `あり、アリス様`)
    - Optional known-reading prefix before Kanji names (`みす、美鈴先輩` when `reading="みすず"`)
    Never skips unrelated characters, never crosses sentence/quote boundaries, and guards leading interjections.
    """
    if not chunk_text or not alias_surface or len(alias_surface) < 2 or len(alias_surface) > 16:
        return []
    if not any(ord(ch) > 127 for ch in alias_surface):
        return []
    if not _HAS_STUTTER_TRIGGER_RE.search(chunk_text):
        return []

    norm_alias = _normalize_for_align(alias_surface)
    L = len(norm_alias)
    if L < 2:
        return []

    units = norm_units if norm_units is not None else _build_norm_units(chunk_text)
    n_units = len(units)
    if n_units < L:
        return []

    # Fast anchor check: last character of alias must exist in normalized view
    last_ch = norm_alias[-1]
    first_ch = norm_alias[0]
    if norm_index is not None and last_ch not in norm_index:
        return []
    if norm_index is None and not any(u[0] == last_ch for u in units):
        return []

    start_indices = norm_index.get(first_ch, []) if norm_index is not None else [
        i for i, unit in enumerate(units) if unit[0] == first_ch
    ]
    if not start_indices and not reading:
        return []

    max_window = L + 10
    raw_hits: List[Tuple[int, int, str]] = []

    for start_idx in start_indices:
        orig_start = units[start_idx][1]
        # State: (j, h, r, e, pauses, after_pause, flags)
        # flags bit 1: restart at k==0; bit 2: mid_repeat at k>0; bit 4: pause/elongation
        states: Set[Tuple[int, int, int, int, int, bool, int]] = {(1, 1, 0, 0, 0, False, 0)}
        best_end: Optional[Tuple[int, int]] = None  # (orig_end, flags)

        limit = min(n_units, start_idx + max_window)
        for i in range(start_idx + 1, limit):
            if not states:
                break
            u_ch, _, u_end = units[i]
            if u_ch in _STUTTER_HARD_STOP_CHARS:
                break

            is_pause = u_ch in _STUTTER_PAUSE_CHARS
            is_elong = u_ch in _STUTTER_ELONG_CHARS
            next_states: Set[Tuple[int, int, int, int, int, bool, int]] = set()

            for j, h, r, e, pauses, after_pause, flags in states:
                if j == L:
                    continue
                # 1) Normal exact consumption
                if u_ch == norm_alias[j]:
                    nj = j + 1
                    nh = max(h, nj)
                    if nj == L:
                        if best_end is None or u_end < best_end[0]:
                            best_end = (u_end, flags)
                    else:
                        next_states.add((nj, nh, r, e, 0, False, flags))

                # 2) Bounded pause (max 3 consecutive pause chars)
                if is_pause and pauses < 3:
                    next_states.add((j, h, r, e, pauses + 1, True, flags | 4))

                # 3) Bounded elongation (max 2 elongations; `っ` also permits replay boundary)
                if is_elong and e < 2 and _valid_elongation(u_ch, units[i - 1][0]):
                    next_states.add((j, h, r, e + 1, pauses, after_pause or (u_ch == "っ"), flags | 4))

                # 4) Bounded replay backtrack after pause/っ (max 2 restarts, max 4-unit backtrack span)
                if after_pause and r < 2 and j == h and h > 0:
                    lo = max(0, h - 4)
                    for k in range(lo, h):
                        if u_ch == norm_alias[k]:
                            nj = k + 1
                            new_flags = flags | (1 if k == 0 else 2)
                            if nj == L:
                                if best_end is None or u_end < best_end[0]:
                                    best_end = (u_end, new_flags)
                            else:
                                next_states.add((nj, h, r + 1, e, 0, False, new_flags))

            # Prune state set conservatively to keep bounded cost
            if len(next_states) > 24:
                next_states = set(
                    sorted(next_states, key=lambda st: (-st[1], -st[0], st[2], st[3]))[:24]
                )
            states = next_states

        if best_end is not None:
            orig_end, flags = best_end
            surface = chunk_text[orig_start:orig_end]
            if surface == alias_surface:
                continue
            # Guard word-start restart against eating tail of preceding word (`そこ、ことちゃん`)
            if (flags & 1) and not _is_clean_left_boundary(chunk_text, orig_start):
                continue
            if flags & 1:
                stutter_kind = "restart"
            elif flags & 2:
                stutter_kind = "mid_repeat"
            else:
                stutter_kind = "pause_only"
            raw_hits.append((orig_start, orig_end, stutter_kind))

    # Interjection guard: for `「あ、アリス様」` / `「あ、アリ、アリス様」`, do not swallow standalone
    # leading interjection (`あ/え/お/い/う/ん` + pause) if the remaining tail already matches `alias_surface`.
    filtered_hits: List[Tuple[int, int, str]] = []
    for s, e, kind in raw_hits:
        if kind == "restart":
            head_norm = _normalize_for_align(chunk_text[s : s + 1])
            if head_norm in _STUTTER_INTERJECTION_KANA and (s + 1) < e and chunk_text[s + 1] in _STUTTER_PAUSE_CHARS:
                # Advance past pause chars
                tail_start = s + 1
                while tail_start < e and chunk_text[tail_start] in _STUTTER_PAUSE_CHARS:
                    tail_start += 1
                tail_slice = chunk_text[tail_start:e]
                if tail_slice == alias_surface or any(
                    os == tail_start and oe == e for os, oe, _ in raw_hits
                ):
                    continue
        filtered_hits.append((s, e, kind))

    # Optional Kanji known-reading prefix extension (ONLY when reading is explicitly provided)
    if reading and "\u4e00" <= alias_surface[0] <= "\u9fff":
        norm_reading = _normalize_for_align(reading)
        if norm_reading:
            base_spans: List[Tuple[int, int]] = [
                (m.start(), m.end()) for m in re.finditer(re.escape(alias_surface), chunk_text)
            ] + [(s, e) for s, e, _ in filtered_hits]
            seen_ext: Set[Tuple[int, int]] = set()
            for b_start, b_end in base_spans:
                # Scan up to 2 repetitions of a non-empty prefix of `norm_reading` immediately left of `b_start`
                cur = b_start
                reps = 0
                while reps < 2 and cur > 0:
                    # Must end with 1..3 pause chars right before `cur`
                    p_end = cur
                    p_start = p_end
                    while p_start > 0 and chunk_text[p_start - 1] in _STUTTER_PAUSE_CHARS and (p_end - p_start) < 3:
                        p_start -= 1
                    if p_start == p_end:
                        break
                    # Optional 0..2 elongation chars before pause
                    el_start = p_start
                    while el_start > 0 and _kata_to_hira_char(chunk_text[el_start - 1]) in _STUTTER_ELONG_CHARS and (p_start - el_start) < 2:
                        el_start -= 1
                    # Match longest valid prefix of `norm_reading` (1..4 chars) ending at `el_start` with clean left boundary
                    matched_prefix_start: Optional[int] = None
                    for plen in range(min(4, len(norm_reading), el_start), 0, -1):
                        cand_start = el_start - plen
                        if not _is_clean_left_boundary(chunk_text, cand_start):
                            continue
                        cand_norm = _normalize_for_align(chunk_text[cand_start:el_start])
                        if cand_norm == norm_reading[:plen]:
                            # Avoid swallowing standalone interjection single char (`あ、`)
                            if plen == 1 and cand_norm in _STUTTER_INTERJECTION_KANA:
                                continue
                            matched_prefix_start = cand_start
                            break
                    if matched_prefix_start is None:
                        break
                    cur = matched_prefix_start
                    reps += 1
                if reps > 0 and (cur, b_end) not in seen_ext:
                    seen_ext.add((cur, b_end))
                    filtered_hits.append((cur, b_end, "restart"))

    # Deduplicate overlapping stutter hits for the same alias, preferring longest span
    filtered_hits.sort(key=lambda item: (-(item[1] - item[0]), item[0]))
    accepted: List[Tuple[int, int, str]] = []
    for s, e, kind in filtered_hits:
        if any(not (e <= as_ or s >= ae) for as_, ae, _ in accepted):
            continue
        accepted.append((s, e, kind))
    accepted.sort(key=lambda item: item[0])
    return accepted


def _find_stutter_match(chunk_text: str, src: str, reading: str = "") -> Optional[Tuple[int, int, str]]:
    """Return first bounded stutter alignment hit `(start, end, stutter_kind)` if present."""
    hits = align_stutter_occurrences(chunk_text, src, reading=reading)
    return hits[0] if hits else None


def _allow_stutter_masking_for_entry(entry: GlossaryEntry) -> bool:
    """Allow stutter placeholder masking for manual/work terms and full auto-locked honorific names."""
    if entry.source != "auto":
        return True
    return len(entry.src) >= 4 and entry.src.endswith(_ALL_ATTACHABLE_SUFFIXES)


def _matches_with_stutter(chunk_text: str, src: str, reading: str = "") -> bool:
    """Allow Japanese hesitation/stutter punctuation between characters of a manual glossary term."""
    return _find_stutter_match(chunk_text, src, reading=reading) is not None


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
        elif (
            allow_stutter
            and entry.source != "auto"
            and _matches_with_stutter(chunk_text, entry.src, reading=entry.reading)
        ):
            matched.append(entry)
    matched.sort(key=lambda item: (-len(item.src), item.src))
    return matched


def _extract_jp_name_honorific_occurrences(
    chunk_text: str,
) -> List[Tuple[int, int, str, str, str]]:
    """Extract all non-overlapping `(start, end, full_match, stem, suffix)` occurrences in `chunk_text`."""
    if not chunk_text:
        return []

    # Name spans have bounded lengths; byte occupancy avoids quadratic overlap scans
    # during a whole-document registry build with thousands of repeated mentions.
    occupied = bytearray(len(chunk_text))
    results: List[Tuple[int, int, str, str, str]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(occupied[start:end])

    def _record(start: int, end: int, full: str, stem: str, suffix: str) -> None:
        if not _overlaps(start, end):
            occupied[start:end] = b"\x01" * (end - start)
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


def build_document_name_registry(
    full_text: str,
    manual_entries: Sequence[GlossaryEntry] = (),
    naming_policy: NamingPolicy | str = DEFAULT_NAMING_POLICY,
) -> DocumentNameRegistry:
    """Scan full document/chapter once to build a frozen read-only name registry.

    Separates "knowing that `ことちゃん` exists in the document" from "globally locking bare `こと`":
    - `full_names`: all honorific full forms (`ことちゃん`, `美鈴先輩`) for cross-chunk stutter alignment
    - `safe_bare_stems`: non-ambiguous bare stems (`美鈴`, `姫崎`) safe for cross-chunk bare lock
    - `vocative_stems`: ambiguous hiragana nickname stems (`こと`) eligible ONLY in strong vocative slots
    - `reading_map`: explicit user/work kana readings keyed by `src`
    """
    policy = parse_naming_policy(naming_policy)
    reading_map: Dict[str, str] = {}
    manual_src_set: Set[str] = set()
    aliases: List[NameAlias] = []
    seen_alias_keys: Set[Tuple[str, str]] = set()

    for entry in manual_entries:
        if entry.source != "auto" and entry.src:
            manual_src_set.add(entry.src)
            if entry.reading:
                reading_map[entry.src] = entry.reading
            key = (entry.src, entry.source)
            if key not in seen_alias_keys:
                seen_alias_keys.add(key)
                aliases.append(
                    NameAlias(
                        surface=entry.src,
                        reading=entry.reading,
                        evidence=entry.source,
                        bare_policy="disabled",
                        canonical_src=entry.src,
                        note=entry.note,
                    )
                )

    if not full_text or policy not in (
        NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS,
        NamingPolicy.KEEP_JP_NAMES_ONLY,
    ):
        return DocumentNameRegistry(
            aliases=tuple(aliases),
            full_names=(),
            safe_bare_stems=(),
            vocative_stems=(),
            reading_map=reading_map,
        )

    full_names_set: Set[str] = set()
    safe_stems_set: Set[str] = set()
    vocative_stems_map: Dict[str, str] = {}

    for _, _, full, stem, _ in _extract_jp_name_honorific_occurrences(full_text):
        if stem and full:
            full_names_set.add(full)
            key = (full, "honorific")
            if key not in seen_alias_keys:
                seen_alias_keys.add(key)
                aliases.append(
                    NameAlias(
                        surface=full,
                        reading=reading_map.get(full, ""),
                        evidence="honorific",
                        bare_policy="disabled",
                        canonical_src=full,
                    )
                )
            if len(stem) >= 2 and stem not in manual_src_set:
                if stem in _HIRAGANA_COMMON_NOUN_NO_BARE_LOCK:
                    vocative_stems_map.setdefault(stem, full)
                else:
                    safe_stems_set.add(stem)

    for stem in sorted(safe_stems_set, key=lambda s: (-len(s), s)):
        key = (stem, "safe_bare")
        if key not in seen_alias_keys:
            seen_alias_keys.add(key)
            aliases.append(
                NameAlias(
                    surface=stem,
                    reading=reading_map.get(stem, ""),
                    evidence="honorific",
                    bare_policy="safe",
                    canonical_src=stem,
                )
            )

    for stem, full in sorted(vocative_stems_map.items(), key=lambda kv: (-len(kv[0]), kv[0])):
        key = (stem, "vocative_only")
        if key not in seen_alias_keys:
            seen_alias_keys.add(key)
            aliases.append(
                NameAlias(
                    surface=stem,
                    reading="",
                    evidence="honorific",
                    bare_policy="vocative_only",
                    canonical_src=full,
                    note="人名，呼语",
                )
            )

    return DocumentNameRegistry(
        aliases=tuple(aliases),
        full_names=tuple(sorted(full_names_set, key=lambda s: (-len(s), s))),
        safe_bare_stems=tuple(sorted(safe_stems_set, key=lambda s: (-len(s), s))),
        vocative_stems=tuple(sorted(vocative_stems_map.keys(), key=lambda s: (-len(s), s))),
        reading_map=reading_map,
    )


def discover_document_name_locks(
    full_text: str,
    manual_entries: Sequence[GlossaryEntry] = (),
    naming_policy: NamingPolicy | str = DEFAULT_NAMING_POLICY,
) -> List[GlossaryEntry]:
    """Scan full document/chapter to propagate bare name stems (len>=2) seen with honorifics across all chunks."""
    registry = build_document_name_registry(
        full_text,
        manual_entries=manual_entries,
        naming_policy=naming_policy,
    )
    return [
        GlossaryEntry(src=stem, dst=stem, note="", source="auto")
        for stem in registry.safe_bare_stems
    ]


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


def format_glossary_note(entry: GlossaryEntry) -> str:
    """Project explicit metadata into the legacy three-column text/UI representation."""
    note = entry.note
    for pattern, label, value in (
        (_NOTE_KIND_RE, "kind", entry.kind), (_NOTE_READING_RE, "reading", entry.reading),
    ):
        if value:
            match = pattern.search(note)
            if match:
                note = note[:match.start(1)] + value + note[match.end(1):]
            else:
                note = (note + " " + label + ":" + value).strip()
    return note


def format_glossary_entries(entries: Sequence[GlossaryEntry]) -> str:
    """Serialize `GlossaryEntry` items to `src=dst=note` lines."""
    lines: List[str] = []
    for entry in entries:
        if not entry.src or not entry.dst:
            continue
        note = format_glossary_note(entry)
        if note:
            lines.append(f"{entry.src}={entry.dst}={note}")
        else:
            lines.append(f"{entry.src}={entry.dst}")
    return "\n".join(lines)


_PERSON_NOTE_RE = re.compile(
    r"^(?:(?:日本|日文|女性|男性|女|男)?(?:人名|角色|人物|昵称|称呼|敬称|姓名|原名)"
    r"(?:锁定)?|前辈|老师|姐姐|哥哥)$"
)

_VOCATIVE_NEGATIVE_FOLLOW_RE = re.compile(
    r"^[、,…\s]*(?:が[あ-ん]|を|は[あ-ん]|に(?:なる|する|ついて)|で(?:ある|す)|"
    r"も(?:ある|ない|なく|同じ)|の(?:意味|話|よう)|へ(?:の|と)|という|だ(?:け|から|と)|"
    r"です|ばかり|だけ|なんて|ある|ない|なる|する|できる|言わ|思|知)"
)

_UNKNOWN_STUTTER_HONORIFICS: Tuple[str, ...] = (
    "お姉さま",
    "お姉様",
    "お姉ちゃん",
    "お姉さん",
    "お兄さま",
    "お兄様",
    "お兄ちゃん",
    "お兄さん",
    "お嬢さま",
    "お嬢様",
    "ちゃん",
    "先輩",
    "せんぱい",
    "先生",
    "せんせい",
    "さん",
    "さま",
    "くん",
    "様",
)


def _is_validated_name_with_honorific(src: str) -> bool:
    """Return True iff `src` is a complete validated `stem + honorific` name (not a standalone title)."""
    if not src or len(src) < 3:
        return False
    occs = _extract_jp_name_honorific_occurrences(src)
    return any(s == 0 and e == len(src) and bool(stem) for s, e, _, stem, _ in occs)


def _should_hard_mask_entry(entry: GlossaryEntry) -> bool:
    """Conservatively decide whether `entry` should be hard-masked via `Nxx` placeholder.

    - Identity non-ASCII entries (`src == dst`) are always hard-masked.
    - Explicit `kind="general"` on non-identity entries is soft-prompt only.
    - Explicit `kind in ("person", "address")` is hard-masked.
    - Legacy `src != dst` entries are hard-masked ONLY when backed by an explicit person/name note
      or a validated `stem + honorific` surface (never arbitrary verbs or phrases).
    """
    if not entry.src or not any(ord(ch) > 127 for ch in entry.src):
        return False
    if entry.src == entry.dst:
        return True
    if entry.kind == "general":
        return False
    if entry.kind in ("person", "address"):
        return True
    note = (entry.note or "").strip()
    if note and any(_PERSON_NOTE_RE.fullmatch(part.strip()) for part in re.split(r"[,，;；|\s]+", note)):
        return True
    if _is_validated_name_with_honorific(entry.src):
        return True
    return False


def _render_protected_target(
    entry: GlossaryEntry,
    surface: str,
    stutter_kind: str,
) -> str:
    """Render deterministic target text for a hard-masked occurrence.

    - `src == dst`: preserve exact original Japanese surface verbatim (including stutters).
    - `src != dst`: render `dst`; for word-start `restart` stutters only, emit concise `首字、dst`
      (e.g. `こ、こと、ちゃん` -> `琴、琴音酱`). Pause-only and mid-word repeats stay conservative (`dst`).
    """
    if entry.src == entry.dst:
        return surface
    if stutter_kind == "restart" and len(entry.dst) >= 2:
        return f"{entry.dst[0]}、{entry.dst}"
    return entry.dst


def _find_vocative_stem_occurrences(
    chunk_text: str,
    vocative_stems: Sequence[str],
) -> List[Tuple[int, int, str]]:
    """Find strong quote-anchored vocative occurrences of ambiguous nickname stems (e.g. `「こと！」`)."""
    if not chunk_text or not vocative_stems:
        return []
    hits: List[Tuple[int, int, str]] = []
    for stem in vocative_stems:
        if not stem or stem not in chunk_text:
            continue
        esc = re.escape(stem)
        # 1) Standalone call inside quotes: `「こと！」`, `｢こと？｣`, `「ことっ！」`
        for m in re.finditer(
            rf"(?<=[「『｢])(?:…|ー)?({esc})(?=[っッーぁぃぅぇぉ]*[！!？?…]+[」』｣])",
            chunk_text,
        ):
            hits.append((m.start(1), m.end(1), stem))
        # 2) Opening vocative inside quotes before comma/ellipsis: `「こと、待って！」`
        for m in re.finditer(
            rf"(?<=[「『｢])({esc})(?=[、,…][ぁ-んァ-ヴー一-龥])",
            chunk_text,
        ):
            tail = chunk_text[m.end(1) : m.end(1) + 8]
            if _VOCATIVE_NEGATIVE_FOLLOW_RE.match(tail):
                continue
            hits.append((m.start(1), m.end(1), stem))
    return hits


def _find_unknown_stutter_honorific_occurrences(
    chunk_text: str,
    *,
    norm_units: Optional[List[Tuple[str, int, int]]] = None,
) -> List[Tuple[int, int, str, str]]:
    """Chunk-local fallback for pure-stutter honorific calls not present in registry/glossary.

    Detects patterns like `こ、こと、ちゃん` or `こ、こ、ことちゃん` anchored at an honorific suffix,
    returning `(start, end, surface, suffix)` purely for local surface protection (never creates
    a global bare stem lock or modifies the work glossary).
    """
    if not chunk_text or not _HAS_STUTTER_TRIGGER_RE.search(chunk_text):
        return []
    if _HALFWIDTH_KANA_RE.search(chunk_text):
        units = norm_units if norm_units is not None else _build_norm_units(chunk_text)
        normalized = "".join(unit[0] for unit in units)
        return [
            (units[s][1], units[e - 1][2], chunk_text[units[s][1]:units[e - 1][2]],
             chunk_text[units[e - len(suffix)][1]:units[e - 1][2]])
            for s, e, _, suffix in _find_unknown_stutter_honorific_occurrences(normalized)
        ]
    hits: List[Tuple[int, int, str, str]] = []
    suffix_alt = "|".join(re.escape(s) for s in _UNKNOWN_STUTTER_HONORIFICS)
    for m in re.finditer(rf"({suffix_alt}){_SUFFIX_COMPOUND_GUARD}", chunk_text):
        suf_start, suf_end = m.start(1), m.end(1)
        suffix = m.group(1)
        # With no known name, ちゃんと is an ordinary adverb, not evidence for an honorific.
        ordinary_continuations = {
            "ちゃん": ("と",), "さん": ("ざん", "ぽ", "か", "せい", "こう", "すう"),
            "さま": ("ざま", "よ"),
        }
        if chunk_text.startswith(ordinary_continuations.get(suffix, ()), suf_end):
            continue
        # Look left up to 12 chars, stopping at sentence/quote/newline boundaries
        win_start = max(0, suf_start - 12)
        left_slice = chunk_text[win_start:suf_start]
        for idx in range(len(left_slice) - 1, -1, -1):
            if left_slice[idx] in _STUTTER_HARD_STOP_CHARS:
                win_start = win_start + idx + 1
                left_slice = chunk_text[win_start:suf_start]
                break
        if not left_slice or not any(ch in _STUTTER_PAUSE_CHARS for ch in left_slice):
            continue
        # Match boundary-anchored kana stutter segments immediately preceding suffix (with optional pause before suffix)
        sm = re.search(
            r"(?<![ぁ-んァ-ヴー一-龥々ヶ])([ぁ-んァ-ヴー]+(?:[、,…・､･っッー\s]{1,3}[ぁ-んァ-ヴー]+)+)[、,…・､･っッー\s]{0,3}$",
            left_slice,
        )
        if not sm:
            continue
        raw_stem_part = sm.group(1)
        segments = list(re.finditer(r"[^、,…・､･\s]+", raw_stem_part))
        segs = [m.group(0) for m in segments]
        if len(segs) < 2:
            continue
        # Require explicit repetition structure (e.g. `こ` -> `こと` or `こ` -> `こ` -> `こと`)
        last_seg = segs[-1].rstrip("っッーぁぃぅぇぉァィゥェォ")
        prev_seg = segs[-2].rstrip("っッーぁぃぅぇぉァィゥェォ")
        if len(last_seg) < 2 or len(last_seg) > 6 or not prev_seg:
            continue
        if last_seg in _HIRAGANA_NON_NAME_STEMS or last_seg in _KATAKANA_NON_NAME_STEMS:
            continue
        last_norm = _normalize_for_align(last_seg)
        prev_norm = _normalize_for_align(prev_seg)
        if not last_norm.startswith(prev_norm):
            continue
        # Guard against leading standalone interjection (`あ、`) unless repeated
        if len(segs) == 2 and len(prev_norm) == 1 and prev_norm in _STUTTER_INTERJECTION_KANA:
            continue
        # Only include contiguous, validated prefix repetitions, never unrelated earlier speech.
        first_segment = len(segs) - 2
        while first_segment > 0 and len(segs) - first_segment < 3:
            previous = _normalize_for_align(segs[first_segment - 1].rstrip("っッーぁぃぅぇぉァィゥェォ"))
            if not previous or not last_norm.startswith(previous):
                break
            first_segment -= 1
        hit_start = win_start + sm.start(1) + segments[first_segment].start()
        surface = chunk_text[hit_start:suf_end]
        hits.append((hit_start, suf_end, surface, suffix))
    return hits


def resolve_overlapping_occurrences(
    hits: Sequence[ProtectedOccurrence],
) -> List[ProtectedOccurrence]:
    """Arbitrate overlapping occurrence spans strictly by priority, span length, and match reliability.

    Order: `priority (manual=3 > work=2 > auto=1)` -> `longer span` -> `exact > stutter > vocative` -> `earlier start`.
    Both hard-masked and soft-prompt occurrences reserve their intervals so lower-priority auto locks
    can never intrude into higher-priority manual/work spans.
    """
    if not hits:
        return []
    kind_rank = {"exact": 0, "stutter": 1, "vocative": 2}
    ordered = sorted(
        dict.fromkeys(hits),
        key=lambda h: (
            -h.priority,
            -(h.end - h.start),
            kind_rank.get(h.match_kind, 3),
            h.start,
        ),
    )
    selected: List[ProtectedOccurrence] = []
    starts: List[int] = []
    for cand in ordered:
        if cand.start >= cand.end:
            continue
        index = bisect_left(starts, cand.start)
        if index and selected[index - 1].end > cand.start:
            continue
        if index < len(selected) and selected[index].start < cand.end:
            continue
        starts.insert(index, cand.start)
        selected.insert(index, cand)
    return selected


def resolve_chunk_glossary(
    chunk_text: str,
    manual_entries: Sequence[GlossaryEntry],
    naming_policy: NamingPolicy | str = DEFAULT_NAMING_POLICY,
    registry: Optional[DocumentNameRegistry] = None,
) -> ChunkGlossaryPlan:
    """Build per-chunk glossary, arbitrated character-offset occurrences, and QC whitelist.

    Strictly enforces `Temporary Extra (3) > Work Glossary (2) > Auto Naming Policy (1)` across
    exact hits, bounded stutter alignments, conditional vocatives, and local pure-stutter fallbacks.
    """
    policy = parse_naming_policy(naming_policy)
    incoming_manual = [entry for entry in manual_entries if entry.source != "auto"]
    incoming_auto = [entry for entry in manual_entries if entry.source == "auto"]

    has_stutter_trigger = bool(chunk_text and _HAS_STUTTER_TRIGGER_RE.search(chunk_text))
    norm_units = _build_norm_units(chunk_text) if has_stutter_trigger else None
    norm_index: Dict[str, List[int]] = {}
    for i, unit in enumerate(norm_units or ()):
        norm_index.setdefault(unit[0], []).append(i)

    reading_map: Dict[str, str] = dict(registry.reading_map) if registry else {}
    for entry in incoming_manual:
        if entry.reading:
            reading_map.setdefault(entry.src, entry.reading)

    candidate_hits: List[ProtectedOccurrence] = []
    matched_manual_map: Dict[str, GlossaryEntry] = {}

    # 1. Manual & Work entries (priority 3 / 2): collect exact + bounded stutter hits
    for entry in incoming_manual:
        if not entry.src:
            continue
        prio = _glossary_priority(entry.source)
        entry_reading = entry.reading or reading_map.get(entry.src, "")
        exact_matches = list(re.finditer(re.escape(entry.src), chunk_text)) if entry.src in chunk_text else []
        stutter_matches = align_stutter_occurrences(
            chunk_text, entry.src, reading=entry_reading, norm_units=norm_units,
            norm_index=norm_index,
        ) if has_stutter_trigger else []
        if not exact_matches and not stutter_matches:
            continue
        hard_mask = _should_hard_mask_entry(entry)
        hit_found = False

        if exact_matches:
            for m in exact_matches:
                hit_found = True
                surface = m.group(0)
                rendered = _render_protected_target(entry, surface, "") if hard_mask else ""
                candidate_hits.append(
                    ProtectedOccurrence(
                        start=m.start(),
                        end=m.end(),
                        surface=surface,
                        canonical=entry.src,
                        dst=entry.dst,
                        rendered=rendered,
                        priority=prio,
                        source=entry.source,
                        match_kind="exact",
                        stutter_kind="",
                        hard_mask=hard_mask,
                        note=entry.note,
                    )
                )

        if stutter_matches:
            for s_start, s_end, s_kind in stutter_matches:
                hit_found = True
                surface = chunk_text[s_start:s_end]
                rendered = _render_protected_target(entry, surface, s_kind) if hard_mask else ""
                candidate_hits.append(
                    ProtectedOccurrence(
                        start=s_start,
                        end=s_end,
                        surface=surface,
                        canonical=entry.src,
                        dst=entry.dst,
                        rendered=rendered,
                        priority=prio,
                        source=entry.source,
                        match_kind="stutter",
                        stutter_kind=s_kind,
                        hard_mask=hard_mask,
                        note=entry.note,
                    )
                )

        if hit_found:
            # Keep highest-priority entry per `src`
            prev = matched_manual_map.get(entry.src)
            if prev is None or prio > _glossary_priority(prev.source):
                matched_manual_map[entry.src] = entry

    # Pre-arbitrate manual/work intervals to check uncovered auto intervals accurately
    manual_selected = resolve_overlapping_occurrences(candidate_hits)
    manual_src_set = set(matched_manual_map.keys())

    def _manual_covers(start: int, end: int) -> bool:
        if start >= end:
            return True
        return any(not (end <= m.start or start >= m.end) for m in manual_selected)

    def _can_emit_auto(src_token: str) -> bool:
        return bool(src_token) and (src_token not in manual_src_set)

    auto_map: Dict[str, GlossaryEntry] = {}

    if policy in (
        NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS,
        NamingPolicy.KEEP_JP_NAMES_ONLY,
    ):
        # 2a. Document-level safe bare stems (`incoming_auto` + `registry.safe_bare_stems`)
        safe_auto_entries: Dict[str, GlossaryEntry] = {
            e.src: e for e in incoming_auto if e.src
        }
        if registry:
            for stem in registry.safe_bare_stems:
                safe_auto_entries.setdefault(
                    stem, GlossaryEntry(src=stem, dst=stem, note="", source="auto")
                )

        for auto_entry in safe_auto_entries.values():
            if not _can_emit_auto(auto_entry.src) or auto_entry.src not in chunk_text:
                continue
            for m in re.finditer(re.escape(auto_entry.src), chunk_text):
                if _manual_covers(m.start(), m.end()):
                    continue
                auto_map.setdefault(auto_entry.src, auto_entry)
                candidate_hits.append(
                    ProtectedOccurrence(
                        start=m.start(),
                        end=m.end(),
                        surface=m.group(0),
                        canonical=auto_entry.src,
                        dst=auto_entry.dst,
                        rendered=m.group(0),
                        priority=1,
                        source="auto",
                        match_kind="exact",
                        hard_mask=True,
                        note=auto_entry.note,
                    )
                )

        # 2b. Per-chunk honorific & bare-stem occurrences
        chunk_full_names: Set[str] = set()
        scanned_bare_stems: Set[str] = set()
        occurrences = _extract_jp_name_honorific_occurrences(chunk_text)
        for start, end, full_match, stem, suffix in occurrences:
            if stem:
                chunk_full_names.add(full_match)
            stem_end = start + len(stem)
            stem_covered = _manual_covers(start, stem_end) if stem else True
            suffix_covered = _manual_covers(stem_end, end) if suffix else True

            if stem_covered and suffix_covered:
                continue

            if policy == NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS:
                if stem:
                    if not stem_covered and not suffix_covered:
                        if _can_emit_auto(full_match):
                            auto_entry = auto_map.setdefault(
                                full_match,
                                GlossaryEntry(src=full_match, dst=full_match, note="", source="auto"),
                            )
                            candidate_hits.append(
                                ProtectedOccurrence(
                                    start=start,
                                    end=end,
                                    surface=full_match,
                                    canonical=full_match,
                                    dst=full_match,
                                    rendered=full_match,
                                    priority=1,
                                    source="auto",
                                    match_kind="exact",
                                    hard_mask=True,
                                    note=auto_entry.note,
                                )
                            )
                        # Dual-lock safe bare stem (len>=2, excluding common nouns like こと/もの/ひと)
                        if (
                            len(stem) >= 2
                            and stem not in _HIRAGANA_COMMON_NOUN_NO_BARE_LOCK
                            and _can_emit_auto(stem)
                            and stem not in scanned_bare_stems
                        ):
                            scanned_bare_stems.add(stem)
                            auto_entry = auto_map.setdefault(
                                stem,
                                GlossaryEntry(src=stem, dst=stem, note="", source="auto"),
                            )
                            for sm in re.finditer(re.escape(stem), chunk_text):
                                if not _manual_covers(sm.start(), sm.end()):
                                    candidate_hits.append(
                                        ProtectedOccurrence(
                                            start=sm.start(),
                                            end=sm.end(),
                                            surface=sm.group(0),
                                            canonical=stem,
                                            dst=stem,
                                            rendered=sm.group(0),
                                            priority=1,
                                            source="auto",
                                            match_kind="exact",
                                            hard_mask=True,
                                            note=auto_entry.note,
                                        )
                                    )
                    elif not stem_covered and suffix_covered:
                        if _can_emit_auto(stem):
                            auto_map.setdefault(
                                stem,
                                GlossaryEntry(src=stem, dst=stem, note="", source="auto"),
                            )
                            candidate_hits.append(
                                ProtectedOccurrence(
                                    start=start,
                                    end=stem_end,
                                    surface=stem,
                                    canonical=stem,
                                    dst=stem,
                                    rendered=stem,
                                    priority=1,
                                    source="auto",
                                    match_kind="exact",
                                    hard_mask=True,
                                    note="",
                                )
                            )
                    elif stem_covered and not suffix_covered:
                        if _can_emit_auto(suffix):
                            auto_map.setdefault(
                                suffix,
                                GlossaryEntry(src=suffix, dst=suffix, note="", source="auto"),
                            )
                            candidate_hits.append(
                                ProtectedOccurrence(
                                    start=stem_end,
                                    end=end,
                                    surface=suffix,
                                    canonical=suffix,
                                    dst=suffix,
                                    rendered=suffix,
                                    priority=1,
                                    source="auto",
                                    match_kind="exact",
                                    hard_mask=True,
                                    note="",
                                )
                            )
                else:
                    if not suffix_covered and _can_emit_auto(suffix):
                        auto_map.setdefault(
                            suffix,
                            GlossaryEntry(src=suffix, dst=suffix, note="", source="auto"),
                        )
                        candidate_hits.append(
                            ProtectedOccurrence(
                                start=start,
                                end=end,
                                surface=suffix,
                                canonical=suffix,
                                dst=suffix,
                                rendered=suffix,
                                priority=1,
                                source="auto",
                                match_kind="exact",
                                hard_mask=True,
                                note="",
                            )
                        )

            elif policy == NamingPolicy.KEEP_JP_NAMES_ONLY:
                if stem and not stem_covered and _can_emit_auto(stem):
                    auto_map.setdefault(
                        stem,
                        GlossaryEntry(src=stem, dst=stem, note="", source="auto"),
                    )
                    candidate_hits.append(
                        ProtectedOccurrence(
                            start=start,
                            end=stem_end,
                            surface=stem,
                            canonical=stem,
                            dst=stem,
                            rendered=stem,
                            priority=1,
                            source="auto",
                            match_kind="exact",
                            hard_mask=True,
                            note="",
                        )
                    )

        # 2c. Cross-chunk & in-chunk stutter alignment for known full honorific names
        if has_stutter_trigger:
            known_full_names = set(chunk_full_names)
            if registry:
                known_full_names.update(registry.full_names)
            for full_name in sorted(known_full_names, key=lambda s: (-len(s), s)):
                if not _can_emit_auto(full_name):
                    continue
                if len(full_name) < 4 or not full_name.endswith(_ALL_ATTACHABLE_SUFFIXES):
                    continue
                for s_start, s_end, s_kind in align_stutter_occurrences(
                    chunk_text,
                    full_name,
                    reading=reading_map.get(full_name, ""),
                    norm_units=norm_units,
                    norm_index=norm_index,
                ):
                    if policy == NamingPolicy.KEEP_JP_NAMES_ONLY:
                        suffix = next((s for s in _ALL_ATTACHABLE_SUFFIXES if full_name.endswith(s)), "")
                        stem = full_name[:-len(suffix)] if suffix else full_name
                        prefix = chunk_text[s_start:s_end]
                        stem_ends = [len(stem)] if prefix.startswith(stem) else []
                        stem_ends.extend(e for s, e, _ in align_stutter_occurrences(
                            prefix, stem, reading=reading_map.get(full_name, "")
                        ) if s == 0)
                        if not stem_ends:
                            continue
                        stem_end = max(stem_ends)
                        # Consume only valid extra stretch at the stem tail; leave honorifics to the model.
                        end_units = _build_norm_units(prefix)
                        extra_count = 0
                        for char, unit_start, unit_end in end_units:
                            if unit_start < stem_end:
                                continue
                            previous = _normalize_for_align(prefix[:stem_end])[-1:]
                            if extra_count >= 2 or not _valid_elongation(char, previous):
                                break
                            stem_end = unit_end
                            extra_count += 1
                        s_end = s_start + stem_end
                        full_name_for_hit = stem
                    else:
                        full_name_for_hit = full_name
                    if _manual_covers(s_start, s_end):
                        continue
                    surface = chunk_text[s_start:s_end]
                    auto_map.setdefault(
                        full_name_for_hit,
                        GlossaryEntry(src=full_name_for_hit, dst=full_name_for_hit, note="", source="auto"),
                    )
                    candidate_hits.append(
                        ProtectedOccurrence(
                            start=s_start,
                            end=s_end,
                            surface=surface,
                            canonical=full_name_for_hit,
                            dst=full_name_for_hit,
                            rendered=surface,
                            priority=1,
                            source="auto",
                            match_kind="stutter",
                            stutter_kind=s_kind,
                            hard_mask=True,
                            note="",
                        )
                    )

        # 2d. Conditional vocative protection for ambiguous stems (`「こと！」`, `「こと、待って！」`)
        if registry and registry.vocative_stems:
            for v_start, v_end, v_stem in _find_vocative_stem_occurrences(
                chunk_text, registry.vocative_stems
            ):
                if _manual_covers(v_start, v_end) or not _can_emit_auto(v_stem):
                    continue
                candidate_hits.append(
                    ProtectedOccurrence(
                        start=v_start,
                        end=v_end,
                        surface=v_stem,
                        canonical=v_stem,
                        dst=v_stem,
                        rendered=v_stem,
                        priority=1,
                        source="auto",
                        match_kind="vocative",
                        hard_mask=True,
                        note="人名，呼语",
                    )
                )

        # 2e. Chunk-local pure-stutter fallback (when no registry/glossary entry caught `こ、こと、ちゃん`)
        if has_stutter_trigger:
            for u_start, u_end, u_surface, u_suffix in _find_unknown_stutter_honorific_occurrences(
                chunk_text, norm_units=norm_units
            ):
                if policy == NamingPolicy.KEEP_JP_NAMES_ONLY:
                    u_end -= len(u_suffix)
                    while u_end > u_start and _normalize_for_align(chunk_text[u_end - 1]) in _STUTTER_PAUSE_CHARS:
                        u_end -= 1
                    u_surface = chunk_text[u_start:u_end]
                if _manual_covers(u_start, u_end):
                    continue
                candidate_hits.append(
                    ProtectedOccurrence(
                        start=u_start,
                        end=u_end,
                        surface=u_surface,
                        canonical=u_surface,
                        dst=u_surface,
                        rendered=u_surface,
                        priority=1,
                        source="auto",
                        match_kind="stutter",
                        stutter_kind="restart",
                        hard_mask=True,
                        note=_infer_placeholder_semantic_note(u_suffix),
                    )
                )

    # 3. Unified overlap arbitration across ALL hits (`manual > work > auto`)
    selected_occurrences = resolve_overlapping_occurrences(candidate_hits)

    matched_manual = sorted(
        matched_manual_map.values(),
        key=lambda item: (-_glossary_priority(item.source), -len(item.src), item.src),
    )
    auto_entries = sorted(auto_map.values(), key=lambda item: (-len(item.src), item.src))
    effective_entries = merge_glossaries(matched_manual, auto_entries)

    # Build QC whitelist spans:
    # - `soft_protected_spans`: explicit non-placeholder terms only
    # - `protected_spans`: full backward-compatible span list for legacy callers
    protected_set: Set[str] = set()
    soft_protected_set: Set[str] = set()
    for occ in selected_occurrences:
        if occ.hard_mask and occ.rendered:
            protected_set.add(occ.rendered)
        elif occ.dst:
            protected_set.add(occ.dst)
            soft_protected_set.add(occ.dst)
    for entry in matched_manual:
        if entry.dst:
            protected_set.add(entry.dst)
            if not _should_hard_mask_entry(entry):
                soft_protected_set.add(entry.dst)
    for entry in auto_entries:
        if entry.dst:
            protected_set.add(entry.dst)

    protected_spans = sorted(protected_set, key=lambda s: (-len(s), s))
    soft_protected_spans = sorted(soft_protected_set, key=lambda s: (-len(s), s))
    return ChunkGlossaryPlan(
        effective_entries=effective_entries,
        manual_entries=matched_manual,
        auto_entries=auto_entries,
        protected_spans=protected_spans,
        occurrences=selected_occurrences,
        soft_protected_spans=soft_protected_spans,
    )


_FULLWIDTH_ASCII_TRANS = str.maketrans(
    "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ"
    "ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ"
    "０１２３４５６７８９",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
)
# X terminates a generated token when the protected occurrence is followed by a digit.
# Tokens may adjoin Japanese or other tokens; raw identifiers are reserved before masking.
_PLACEHOLDER_TOKEN_RE = re.compile(r"[NＮ][0-9０-９]{2,}[XＸ]?")


def _infer_placeholder_semantic_note(original_jp: str, explicit_note: str = "") -> str:
    """Infer concise relationship/role note for masked names/titles so LLM keeps natural tone."""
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
        return "人名，亲昵称呼"
    if original_jp.endswith(("様", "さま", "お嬢さま", "お嬢様", "殿下", "殿")):
        return "敬称"
    if original_jp.endswith("さん"):
        return "人名，礼貌称呼"
    if original_jp.endswith("くん"):
        return "人名，亲近称呼"
    return "人名"


def mask_plan_occurrences(
    chunk_text: str,
    plan: ChunkGlossaryPlan,
) -> MaskingResult:
    """Mask arbitrated `hard_mask=True` occurrences strictly by `[start, end)` slice (zero global `.replace()`)."""
    if not chunk_text or not plan.occurrences:
        return MaskingResult(
            masked_text=chunk_text,
            prompt_glossary=list(plan.effective_entries),
            placeholder_pairs=[],
            expected_counts={},
        )

    hard_occs = [occ for occ in plan.occurrences if occ.hard_mask and occ.rendered]
    if not hard_occs:
        return MaskingResult(
            masked_text=chunk_text,
            prompt_glossary=list(plan.effective_entries),
            placeholder_pairs=[],
            expected_counts={},
        )

    # Keep soft entries (non-hard-masked glossary terms) in prompt glossary
    hard_canonicals = {occ.canonical for occ in hard_occs}
    soft_canonicals = {occ.canonical for occ in plan.occurrences if not occ.hard_mask}
    rewritten_glossary: List[GlossaryEntry] = [
        entry
        for entry in plan.effective_entries
        if (entry.src in soft_canonicals) or (entry.src not in hard_canonicals)
    ]

    counter = 1
    normalized_source = chunk_text.translate(_FULLWIDTH_ASCII_TRANS)
    literal_tokens = tuple({m.group(0).translate(_FULLWIDTH_ASCII_TRANS)
                            for m in _PLACEHOLDER_TOKEN_RE.finditer(chunk_text)})

    def _next_token(terminate: bool) -> str:
        nonlocal counter
        while True:
            tok = f"N{counter:02d}"
            counter += 1
            if tok not in normalized_source:
                return tok + ("X" if terminate else "")

    # Assign one token per unique `(rendered, semantic_note)` pair and replace strictly by offset
    key_to_token: Dict[Tuple[str, str, bool], str] = {}
    placeholder_pairs: List[Tuple[str, str]] = []
    expected_counts: Dict[str, int] = {}

    hard_occs_sorted = sorted(hard_occs, key=lambda o: o.start)
    parts: List[str] = []
    cursor = 0
    for occ in hard_occs_sorted:
        if occ.start < cursor:
            continue
        semantic_note = _infer_placeholder_semantic_note(occ.canonical, occ.note)
        terminate = occ.end < len(chunk_text) and (
            chunk_text[occ.end].isdecimal() or chunk_text[occ.end] in "XＸ"
        )
        key = (occ.rendered, semantic_note, terminate)
        token = key_to_token.get(key)
        if token is None:
            token = _next_token(terminate)
            key_to_token[key] = token
            placeholder_pairs.append((token, occ.rendered))
            expected_counts[token] = 0
            rewritten_glossary.append(
                GlossaryEntry(
                    src=token,
                    dst=token,
                    note=semantic_note,
                    source=occ.source,
                )
            )
        expected_counts[token] += 1
        parts.append(chunk_text[cursor : occ.start])
        parts.append(token)
        cursor = occ.end
    parts.append(chunk_text[cursor:])

    return MaskingResult(
        masked_text="".join(parts),
        prompt_glossary=rewritten_glossary,
        placeholder_pairs=placeholder_pairs,
        expected_counts=expected_counts,
        literal_tokens=literal_tokens,
    )


def apply_identity_placeholders(
    chunk_text: str,
    entries: Sequence[GlossaryEntry],
) -> Tuple[str, List[GlossaryEntry], List[Tuple[str, str]]]:
    """Interval-safe placeholder masking for locked JP names and conservative Chinese person names.

    Replaces arbitrated occurrences strictly by character offset (never global `.replace()`), so
    higher-priority manual terms are never corrupted by lower-priority auto locks.
    Returns `(masked_chunk_text, rewritten_glossary, placeholder_pairs)`.
    """
    if not chunk_text or not entries:
        return chunk_text, list(entries), []

    has_stutter_trigger = bool(_HAS_STUTTER_TRIGGER_RE.search(chunk_text))
    norm_units = _build_norm_units(chunk_text) if has_stutter_trigger else None

    hits: List[ProtectedOccurrence] = []
    for entry in entries:
        if not entry.src:
            continue
        prio = _glossary_priority(entry.source)
        hard_mask = _should_hard_mask_entry(entry)
        if entry.src in chunk_text:
            for m in re.finditer(re.escape(entry.src), chunk_text):
                surface = m.group(0)
                rendered = _render_protected_target(entry, surface, "") if hard_mask else ""
                hits.append(
                    ProtectedOccurrence(
                        start=m.start(),
                        end=m.end(),
                        surface=surface,
                        canonical=entry.src,
                        dst=entry.dst,
                        rendered=rendered,
                        priority=prio,
                        source=entry.source,
                        match_kind="exact",
                        hard_mask=hard_mask,
                        note=entry.note,
                    )
                )
        if has_stutter_trigger and _allow_stutter_masking_for_entry(entry):
            for s_start, s_end, s_kind in align_stutter_occurrences(
                chunk_text,
                entry.src,
                reading=entry.reading,
                norm_units=norm_units,
            ):
                surface = chunk_text[s_start:s_end]
                rendered = _render_protected_target(entry, surface, s_kind) if hard_mask else ""
                hits.append(
                    ProtectedOccurrence(
                        start=s_start,
                        end=s_end,
                        surface=surface,
                        canonical=entry.src,
                        dst=entry.dst,
                        rendered=rendered,
                        priority=prio,
                        source=entry.source,
                        match_kind="stutter",
                        stutter_kind=s_kind,
                        hard_mask=hard_mask,
                        note=entry.note,
                    )
                )

    selected = resolve_overlapping_occurrences(hits)
    temp_plan = ChunkGlossaryPlan(
        effective_entries=list(entries),
        manual_entries=[e for e in entries if e.source != "auto"],
        auto_entries=[e for e in entries if e.source == "auto"],
        protected_spans=[],
        occurrences=selected,
    )
    res = mask_plan_occurrences(chunk_text, temp_plan)
    return res.masked_text, res.prompt_glossary, res.placeholder_pairs


def locate_rendered_intervals(
    text: str, plan: ChunkGlossaryPlan,
) -> List[Tuple[int, int]]:
    """Relocate edited hard targets without granting unlimited string-wide QC exemptions.

    Editing invalidates old offsets. Each target gets at most its source occurrence budget;
    conditional vocatives must still occupy a vocative position in the edited text.
    """
    budgets: Dict[str, int] = {}
    vocative_only: Dict[str, bool] = {}
    for occ in plan.occurrences:
        if occ.hard_mask and occ.rendered:
            budgets[occ.rendered] = budgets.get(occ.rendered, 0) + 1
            vocative_only[occ.rendered] = vocative_only.get(occ.rendered, True) and occ.match_kind == "vocative"
    intervals: List[Tuple[int, int]] = []
    quote_view = text.translate(str.maketrans({"“": "「", "”": "」", "‘": "『", "’": "』"}))
    for target in sorted(budgets, key=lambda t: (-len(t), t)):
        if vocative_only[target]:
            candidates = [(s, e) for s, e, _ in _find_vocative_stem_occurrences(quote_view, (target,))]
        else:
            candidates = ((m.start(), m.end()) for m in re.finditer(re.escape(target), text))
        used = 0
        for start, end in candidates:
            index = bisect_left(intervals, (start,))
            if index and intervals[index - 1][1] > start:
                continue
            if index < len(intervals) and intervals[index][0] < end:
                continue
            intervals.insert(index, (start, end))
            used += 1
            if used >= budgets[target]:
                break
    return intervals


def restore_placeholders_detailed(
    translated_text: str,
    placeholder_pairs: Sequence[Tuple[str, str]],
    expected_counts: Optional[Dict[str, int]] = None,
    literal_tokens: Sequence[str] = (),
    allow_verbatim: bool = False,
) -> RestoreResult:
    """Single-pass callback restoration handling halfwidth/fullwidth tokens, prefix-collision immunity
    (`N10` vs `N100`), occurrence-count integrity checks, and exact restored output intervals for QC.
    """
    if not placeholder_pairs:
        return RestoreResult(
            text=translated_text or "",
            missing_tokens=[],
            extra_tokens=[],
            unknown_tokens=[],
            restored_spans=[],
        )

    token_map: Dict[str, str] = {tok: orig for tok, orig in placeholder_pairs}
    actual_counts: Dict[str, int] = {tok: 0 for tok, _ in placeholder_pairs}
    unknown_tokens: List[str] = []
    literal_token_set = set(literal_tokens)
    restored_spans: List[Tuple[int, int]] = []

    out_parts: List[str] = []
    out_len = 0
    cursor = 0
    for m in _PLACEHOLDER_TOKEN_RE.finditer(translated_text):
        raw_tok = m.group(0)
        norm_tok = raw_tok.translate(_FULLWIDTH_ASCII_TRANS)
        prefix = translated_text[cursor : m.start()]
        if prefix:
            out_parts.append(prefix)
            out_len += len(prefix)
        if norm_tok in token_map:
            replacement = token_map[norm_tok]
            actual_counts[norm_tok] += 1
            span_start = out_len
            out_parts.append(replacement)
            out_len += len(replacement)
            restored_spans.append((span_start, out_len))
        else:
            if norm_tok not in literal_token_set:
                unknown_tokens.append(norm_tok)
            out_parts.append(raw_tok)
            out_len += len(raw_tok)
        cursor = m.end()

    tail = translated_text[cursor:]
    if tail:
        out_parts.append(tail)
    restored_text = "".join(out_parts)

    missing_tokens: List[str] = []
    extra_tokens: List[str] = []
    for tok, orig in placeholder_pairs:
        exp = (expected_counts or {}).get(tok, 1)
        act = actual_counts.get(tok, 0)
        if act < exp:
            # Allow custom/mock responder that preserved `orig` verbatim without using `Nxx`
            if allow_verbatim and act == 0 and orig and translated_text.count(orig) == exp:
                # Record verbatim occurrences as restored spans for QC exemption
                pos = 0
                while True:
                    found = restored_text.find(orig, pos)
                    if found < 0:
                        break
                    restored_spans.append((found, found + len(orig)))
                    pos = found + len(orig)
                continue
            missing_tokens.append(tok)
        elif act > exp:
            extra_tokens.append(tok)

    return RestoreResult(
        text=restored_text,
        missing_tokens=missing_tokens,
        extra_tokens=extra_tokens,
        unknown_tokens=unknown_tokens,
        restored_spans=restored_spans,
    )


def restore_identity_placeholders(
    translated_text: str,
    placeholder_pairs: Sequence[Tuple[str, str]],
    expected_counts: Optional[Dict[str, int]] = None,
) -> Tuple[str, List[str]]:
    """Restore ASCII placeholders back to rendered targets and report any missing tokens."""
    res = restore_placeholders_detailed(
        translated_text,
        placeholder_pairs,
        expected_counts=expected_counts,
    )
    return res.text, res.missing_tokens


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
