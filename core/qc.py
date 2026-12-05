"""Quality-check (QC) engine with protected-span masking, quote normalization, and Yuri pronoun alert."""

from __future__ import annotations

import dataclasses
import re
from typing import List, Sequence, Tuple


REFUSAL_REGEX = re.compile(
    r"(抱歉.{0,16}(无法|不能)|作为.{0,12}(AI|人工智能|语言模型)|"
    r"我无法(翻译|提供|生成|处理|满足)|违反.{0,14}(政策|准则|规定)|"
    r"I\s+cannot\s+(fulfill|translate|provide)|I'm\s+sorry,?\s+but\s+I\s+can't)",
    re.IGNORECASE,
)
REPEATED_PHRASE_REGEX = re.compile(r"(.{4,32}?)\1{3,}", re.DOTALL)
REPEATED_CHAR_REGEX = re.compile(r"(.)\1{14,}")
KANA_REGEX = re.compile(r"[\u3040-\u309F\u30A1-\u30FA\u30FD-\u30FF]")
NON_WS_REGEX = re.compile(r"\S")
SAFE_TA_COMPOUNDS_REGEX = re.compile(
    r"(其他|吉他|维他|排他|利他|他乡|他日|他处|他国|他校|他人|无他|"
    r"他方|他界|他社|他店|他意|他法|他想|他杀|他事|他物|他山|他用|他途|他心|他姓|他族|他省|他县|他市)"
)


@dataclasses.dataclass
class ChunkTranslationResult:
    """In-memory translation result and telemetry for a single chunk."""

    index: int
    src_chars: int
    matched_terms: int
    text: str
    trailing_sep: str
    elapsed_sec: float
    prompt_tokens: int
    completion_tokens: int
    tok_per_sec: float
    retried: bool
    flags: List[str]
    src_text: str = ""
    prev_jp_context: str = ""


def compute_chunk_max_tokens(chunk_text: str) -> int:
    """Compute compact safe per-chunk max_tokens upper bound (128..768)."""
    jp_non_ws = len(NON_WS_REGEX.findall(chunk_text or ""))
    return min(768, max(128, int(jp_non_ws * 1.45) + 64))


def sanitize_model_output(raw_output: str) -> str:
    """Strip special EOS tokens, <think> reasoning blocks, and echoed prompt headers."""
    text = raw_output or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    for token in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "</s>", "<end_of_turn>"):
        text = text.replace(token, "")
    text = re.sub(
        r"^\s*(?:【(?:待翻译译文|中文译文|译文|翻译结果)】|译文[:：])\s*\n?",
        "",
        text.strip(),
    )
    return text.strip()


def mask_protected_spans(
    text: str,
    protected_spans: Sequence[str],
    protected_intervals: Sequence[Tuple[int, int]] = (),
) -> str:
    """Replace exact protected intervals and protected glossary targets with spaces on a text copy."""
    if not text or (not protected_spans and not protected_intervals):
        return text or ""
    masked = text
    if protected_intervals:
        n = len(masked)
        valid = sorted(
            (
                (max(0, min(n, s)), max(0, min(n, e)))
                for s, e in protected_intervals
                if s < e
            ),
            key=lambda iv: iv[0],
        )
        merged: List[Tuple[int, int]] = []
        for s, e in valid:
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        parts: List[str] = []
        cursor = 0
        for s, e in merged:
            parts.append(masked[cursor:s])
            parts.append(" ")
            cursor = e
        parts.append(masked[cursor:])
        masked = "".join(parts)
    # Sort longest-first and replace with a space so adjacent characters never fuse across stripped spans
    for span in sorted({s for s in protected_spans if s}, key=lambda s: (-len(s), s)):
        if span in masked:
            masked = masked.replace(span, " ")
    return masked


def evaluate_qc_flags(
    jp_text: str,
    zh_text: str,
    protected_spans: Sequence[str] = (),
    protected_intervals: Sequence[Tuple[int, int]] = (),
) -> List[str]:
    """Run 5 quality checks (empty/refusal, repetition loop, length ratio, masked kana leak)."""
    flags: List[str] = []
    jp_non_ws = len(NON_WS_REGEX.findall(jp_text or ""))
    zh_non_ws = len(NON_WS_REGEX.findall(zh_text or ""))

    if zh_non_ws == 0:
        flags.append("refusal_suspected")
        return flags

    if REFUSAL_REGEX.search(zh_text[:200]):
        flags.append("refusal_suspected")

    has_phrase_loop = False
    for match in REPEATED_PHRASE_REGEX.finditer(zh_text):
        unit = match.group(1).strip()
        if len(unit) >= 4 and (unit * 3) not in jp_text:
            has_phrase_loop = True
            break

    has_char_loop = False
    for match in REPEATED_CHAR_REGEX.finditer(zh_text):
        ch = match.group(1)
        if ch not in ("…", "—", ".", "-", " ") and (ch * 10) not in jp_text:
            has_char_loop = True
            break

    if has_phrase_loop or has_char_loop:
        flags.append("repetition_loop")

    if jp_non_ws >= 20:
        ratio = zh_non_ws / max(1, jp_non_ws)
        if ratio < 0.25 or ratio > 2.8:
            flags.append("abnormal_length_ratio")

    # Whitelist-masked kana leak check (>6% on remaining non-protected text)
    if zh_non_ws >= 12:
        masked_zh = mask_protected_spans(
            zh_text,
            protected_spans,
            protected_intervals=protected_intervals,
        )
        rem_non_ws = len(NON_WS_REGEX.findall(masked_zh))
        if rem_non_ws > 0:
            kana_count = len(KANA_REGEX.findall(masked_zh))
            if (kana_count / max(1, rem_non_ws)) > 0.06:
                flags.append("kana_leak")

    return flags


def postprocess_chunk_text(
    zh_text: str,
    normalize_quotes: bool = True,
    yuri_pronoun_alert: bool = True,
    protected_spans: Sequence[str] = (),
    protected_intervals: Sequence[Tuple[int, int]] = (),
) -> Tuple[str, bool]:
    """Optional quote normalization + Yuri `他` read-only alert (never converts Kanji or mutates text)."""
    processed = zh_text or ""
    if normalize_quotes:
        processed = (
            processed.replace("「", "“")
            .replace("」", "”")
            .replace("｢", "“")
            .replace("｣", "”")
            .replace("『", "‘")
            .replace("』", "’")
        )

    male_detected = False
    if yuri_pronoun_alert and "他" in processed:
        scrubbed = mask_protected_spans(
            processed,
            protected_spans,
            protected_intervals=protected_intervals,
        )
        scrubbed = SAFE_TA_COMPOUNDS_REGEX.sub("", scrubbed)
        if "他" in scrubbed:
            male_detected = True

    return processed, male_detected
