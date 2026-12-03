"""Multi-encoding `.txt` & spine-ordered `.epub` parsers and layout-preserving exporters."""

from __future__ import annotations

import copy
import dataclasses
import html
import html.entities
import io
import posixpath
import re
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


XHTML_NS = "http://www.w3.org/1999/xhtml"
EPUB_NS = "http://www.idpf.org/2007/ops"
SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"

ET.register_namespace("", XHTML_NS)
ET.register_namespace("epub", EPUB_NS)
ET.register_namespace("svg", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)


_CHAPTER_HEADING_RE = re.compile(
    r"^\s*(?:"
    r"(?:第[一二三四五六七八九十百千零〇0-9０-９]+[章話话節节幕回篇部巻卷]|Chapter\s*[0-9０-９]+|CHAPTER\s*[0-9０-９]+|Episode\s*[0-9０-９]+)"
    r"(?:\s*$|[\s　:：—\-－～~「『【].*)"
    r"|(?:プロローグ|エピローグ|モノローグ|インターリュード|幕間|序章|終章|あとがき|後書き|前書き)"
    r"(?:\s*$|[\s　:：].*)"
    r"|[#＃]{1,4}\s+\S+.*"
    r"|\[newpage\]\s*"
    r")$"
)

_BLOCK_LOCAL_TAGS = frozenset(
    {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote"}
)
_STRUCTURAL_CONTAINER_TAGS = frozenset(
    {
        "div",
        "section",
        "article",
        "main",
        "aside",
        "header",
        "footer",
        "nav",
        "ul",
        "ol",
        "dl",
        "dt",
        "dd",
        "table",
        "thead",
        "tbody",
        "tr",
        "td",
        "th",
        "figure",
        "figcaption",
        "blockquote",
    }
)
_SKIP_INNER_TEXT_TAGS = frozenset({"rt", "rp", "script", "style"})
_HTML_ENTITY_RE = re.compile(r"&([A-Za-z][A-Za-z0-9]+);")
_XML_BUILTIN_ENTITIES = frozenset({"amp", "lt", "gt", "quot", "apos"})
_BR_SENTINEL = "\uE000"


@dataclasses.dataclass
class BookChapter:
    """Single logical chapter parsed from `.txt` or `.epub`."""

    chapter_index: int
    title: str
    jp_text: str
    char_count: int
    spine_href: str = ""
    block_texts: List[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class ParsedBook:
    """Normalized representation of an uploaded `.txt` or `.epub` book."""

    source_type: str  # "txt_book" | "epub_book"
    filename: str
    title: str
    encoding: str
    chapters: List[BookChapter]
    raw_epub_bytes: Optional[bytes] = None


@dataclasses.dataclass
class TranslatedChapterPayload:
    """Translated chapter output ready for `.txt` or `.epub` export."""

    chapter_index: int
    title: str
    jp_text: str
    zh_text: str
    bilingual_pairs: List[Tuple[str, str]]
    block_translations: List[str] = dataclasses.field(default_factory=list)


def _score_decoded_japanese(text: str) -> float:
    """Heuristic score favoring clean Japanese prose and penalizing CP932/EUC-JP mojibake."""
    if not text:
        return 0.0
    sample = text[:16384]
    hira = len(re.findall(r"[\u3040-\u309F]", sample))
    kata = len(re.findall(r"[\u30A0-\u30FF]", sample))
    kanji = len(re.findall(r"[\u4E00-\u9FFF]", sample))
    jp_punct = len(re.findall(r"[「」『』、。！？ー…　]", sample))
    halfwidth_kata = len(re.findall(r"[\uFF61-\uFF9F]", sample))
    repl = sample.count("\ufffd")
    ctrl = sum(1 for ch in sample if ord(ch) < 32 and ch not in ("\n", "\r", "\t"))
    return (
        hira * 2.2
        + kata * 1.8
        + kanji * 1.1
        + jp_punct * 1.5
        - halfwidth_kata * 3.5
        - repl * 15.0
        - ctrl * 10.0
    )


def detect_and_decode_txt(raw_bytes: bytes) -> Tuple[str, str]:
    """Auto-detect `UTF-8 / UTF-8-SIG / CP932 (Shift_JIS) / EUC-JP / UTF-16` and decode cleanly."""
    if not raw_bytes:
        return "", "utf-8"

    # 1. Explicit BOM checks (check 4-byte UTF-32 BOM before 2-byte UTF-16 BOM!)
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        return raw_bytes.decode("utf-8-sig", errors="replace"), "utf-8-sig"
    if raw_bytes.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        return raw_bytes.decode("utf-32", errors="replace"), "utf-32"
    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw_bytes.decode("utf-16", errors="replace"), "utf-16"

    # 1b. ISO-2022-JP 7-bit escape sequence check before strict UTF-8
    if b"\x1b$B" in raw_bytes[:4096] or b"\x1b$@" in raw_bytes[:4096]:
        try:
            return raw_bytes.decode("iso2022_jp"), "iso2022_jp"
        except UnicodeDecodeError:
            pass

    # 2. BOM-less UTF-16 heuristic (high NUL byte ratio on alternating positions)
    probe = raw_bytes[:512]
    if len(probe) >= 8 and probe.count(0) >= len(probe) * 0.25:
        even_nuls = sum(1 for b in probe[0::2] if b == 0)
        odd_nuls = sum(1 for b in probe[1::2] if b == 0)
        enc = "utf-16-le" if odd_nuls >= even_nuls else "utf-16-be"
        try:
            return raw_bytes.decode(enc), enc
        except UnicodeDecodeError:
            return raw_bytes.decode(enc, errors="replace"), enc

    # 3. Strict UTF-8 check
    try:
        decoded_utf8 = raw_bytes.decode("utf-8")
        return decoded_utf8, "utf-8"
    except UnicodeDecodeError:
        pass

    # 4. Score Japanese legacy encodings (CP932 / Shift_JIS vs EUC-JP vs BOM-less UTF-16)
    enc_list: List[str] = ["cp932", "euc_jis_2004", "euc_jp", "utf-8"]
    if len(raw_bytes) % 2 == 0:
        enc_list.extend(["utf-16-le", "utf-16-be"])

    candidates: List[Tuple[float, int, str, str]] = []
    for idx, enc in enumerate(enc_list):
        try:
            strict_text = raw_bytes.decode(enc)
            score = _score_decoded_japanese(strict_text) + 20.0
            canonical = "euc_jp" if enc == "euc_jis_2004" else enc
            candidates.append((score, -idx, canonical, strict_text))
        except UnicodeDecodeError:
            loose_text = raw_bytes.decode(enc, errors="replace")
            score = _score_decoded_japanese(loose_text)
            canonical = "euc_jp" if enc == "euc_jis_2004" else enc
            candidates.append((score, -idx, canonical, loose_text))

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, _, best_enc, best_text = candidates[0]
    return best_text, best_enc


def split_txt_into_chapters(
    raw_text: str,
    default_title: str = "正文",
    auto_split_chars: int = 8000,
) -> List[BookChapter]:
    """Split decoded `.txt` novel into chapters by heading markers or clean paragraph sections."""
    normalized = (raw_text or "").replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if not normalized.strip():
        return []

    lines = normalized.splitlines()
    sections: List[Tuple[str, List[str]]] = []
    pending_titles: List[str] = []
    cur_buf: List[str] = []
    saw_heading = False

    for raw_line in lines:
        stripped = raw_line.strip()
        is_heading = (
            bool(stripped)
            and len(stripped) <= 60
            and _CHAPTER_HEADING_RE.match(stripped) is not None
        )
        if is_heading:
            saw_heading = True
            if cur_buf and "".join(cur_buf).strip():
                joined_title = " / ".join(pending_titles) if pending_titles else "序章 / 前言"
                sections.append((joined_title, cur_buf))
                pending_titles = []
                cur_buf = []
            heading_label = (
                "分页章节"
                if stripped.lower() == "[newpage]"
                else re.sub(r"^[#＃]+\s*", "", stripped).strip()
            )
            if heading_label == "分页章节" and pending_titles:
                pass
            else:
                pending_titles.append(heading_label)
        else:
            cur_buf.append(raw_line)

    if cur_buf and "".join(cur_buf).strip():
        joined_title = " / ".join(pending_titles) if pending_titles else default_title
        sections.append((joined_title, cur_buf))

    if len(sections) == 1 and not saw_heading and len(normalized) > auto_split_chars:
        paras = re.split(r"\n{2,}", normalized)
        part_sections: List[Tuple[str, List[str]]] = []
        part_buf: List[str] = []
        part_len = 0
        part_no = 1
        for p in paras:
            if not p.strip():
                continue
            if part_buf and (part_len + len(p) > auto_split_chars):
                part_sections.append(
                    (f"{default_title}（第 {part_no} 节）", ["\n\n".join(part_buf)])
                )
                part_no += 1
                part_buf = [p]
                part_len = len(p)
            else:
                part_buf.append(p)
                part_len += len(p)
        if part_buf:
            part_sections.append(
                (f"{default_title}（第 {part_no} 节）", ["\n\n".join(part_buf)])
            )
        sections = part_sections

    chapters: List[BookChapter] = []
    for idx, (sec_title, line_list) in enumerate(sections):
        body = "\n".join(line_list).strip("\n")
        if not body.strip():
            continue
        final_title = (
            f"{sec_title} #{idx + 1}" if sec_title == "分页章节" else sec_title
        )
        non_ws = len(re.findall(r"\S", body))
        chapters.append(
            BookChapter(
                chapter_index=len(chapters),
                title=final_title,
                jp_text=body,
                char_count=non_ws,
            )
        )
    return chapters


def parse_txt_book(raw_bytes: bytes, filename: str = "novel.txt") -> ParsedBook:
    """Decode multi-encoding `.txt` bytes and split into structured chapters."""
    decoded, enc = detect_and_decode_txt(raw_bytes)
    stem_title = Path(filename or "novel.txt").stem or "未命名文本"
    chapters = split_txt_into_chapters(decoded, default_title=stem_title)
    return ParsedBook(
        source_type="txt_book",
        filename=Path(filename or "novel.txt").name,
        title=stem_title,
        encoding=enc,
        chapters=chapters,
        raw_epub_bytes=None,
    )


def _local_name(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1].lower()
    return tag.lower()


def _normalize_xhtml_entities(raw_xml: str) -> str:
    """Convert named HTML4/HTML5 entities (e.g. `&nbsp;`) to XML-safe character references."""
    html5_map = getattr(html.entities, "html5", {})

    def _repl(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in _XML_BUILTIN_ENTITIES:
            return match.group(0)
        codepoint = html.entities.name2codepoint.get(name)
        if codepoint is not None:
            return f"&#{codepoint};"
        resolved = html5_map.get(f"{name};") or html5_map.get(name)
        if resolved:
            return "".join(f"&#{ord(ch)};" for ch in resolved)
        return match.group(0)

    return _HTML_ENTITY_RE.sub(_repl, raw_xml)


def _parse_xhtml_bytes(raw_bytes: bytes) -> ET.Element:
    text, _ = detect_and_decode_txt(raw_bytes)
    text = re.sub(r"^\s*<\?xml[^>]*\?>", "", text, count=1).lstrip()
    safe_xml = _normalize_xhtml_entities(text)
    return ET.fromstring(safe_xml)


def _collapse_inline_xml_ws(segment: str) -> str:
    """Collapse XML pretty-printing newlines/indentation inside inline elements without inserting spaces between CJK chars."""
    if not segment:
        return ""
    if not any(ch in segment for ch in ("\n", "\r", "\t")):
        return segment
    # Remove formatting indentation around newlines while keeping single spaces between ASCII words
    cleaned = re.sub(r"[ \t]*[\r\n]+[ \t]*", "", segment)
    return re.sub(r"[ \t\f\v]+", " ", cleaned)


def _extract_clean_jp_from_element(elem: ET.Element) -> str:
    """Extract clean Japanese text from an XHTML block, ignoring `<rt>`/`<rp>` furigana and XML pretty-print newlines."""
    parts: List[str] = []

    def _walk(node: ET.Element) -> None:
        lname = _local_name(node.tag)
        if lname == "br":
            parts.append(_BR_SENTINEL)
            return
        if lname in _SKIP_INNER_TEXT_TAGS:
            return
        if node.text:
            parts.append(_collapse_inline_xml_ws(node.text))
        for child in node:
            _walk(child)
            if child.tail:
                parts.append(_collapse_inline_xml_ws(child.tail))

    _walk(elem)
    raw = "".join(parts)
    cleaned_lines = [ln.strip() for ln in raw.split(_BR_SENTINEL)]
    return "\n".join(ln for ln in cleaned_lines if ln)


def _iter_translatable_blocks_with_parents(
    root: ET.Element,
) -> List[Tuple[ET.Element, ET.Element, int, str]]:
    """Return `(parent_elem, block_elem, child_pos_in_parent, clean_jp_text)` in document order."""
    body: Optional[ET.Element] = None
    for el in root.iter():
        if _local_name(el.tag) == "body":
            body = el
            break
    if body is None:
        return []

    collected: List[Tuple[ET.Element, ET.Element, int, str]] = []

    def _has_nested_block_or_container(el: ET.Element) -> bool:
        for desc in el.iter():
            if desc is el:
                continue
            dl = _local_name(desc.tag)
            if dl in _BLOCK_LOCAL_TAGS or dl in _STRUCTURAL_CONTAINER_TAGS:
                if _extract_clean_jp_from_element(desc).strip() or any(
                    _local_name(sub.tag) in ("img", "svg", "image") for sub in desc.iter()
                ):
                    return True
        return False

    def _traverse(parent: ET.Element) -> None:
        children = list(parent)
        for idx, child in enumerate(children):
            lname = _local_name(child.tag)
            if lname in _SKIP_INNER_TEXT_TAGS:
                continue
            has_nested = _has_nested_block_or_container(child)
            is_leaf_block = (lname in _BLOCK_LOCAL_TAGS and not has_nested) or (
                lname == "div" and not has_nested
            )
            if is_leaf_block:
                jp_txt = _extract_clean_jp_from_element(child)
                if jp_txt.strip():
                    collected.append((parent, child, idx, jp_txt))
            else:
                _traverse(child)

    _traverse(body)
    return collected


def _extract_toc_titles(
    zf: zipfile.ZipFile, opf_dir: str, manifest: Dict[str, Tuple[str, str]]
) -> Dict[str, str]:
    """Extract map of normalized archive path -> chapter title from NCX or EPUB3 nav."""
    toc_map: Dict[str, str] = {}
    for _, (href, mtype) in manifest.items():
        clean_href = urllib.parse.unquote(href.split("#", 1)[0])
        if not clean_href:
            continue
        norm_path = posixpath.normpath(posixpath.join(opf_dir, clean_href))
        if norm_path not in zf.namelist():
            continue
        try:
            if "dtbncx" in mtype or norm_path.lower().endswith(".ncx"):
                ncx_root = _parse_xhtml_bytes(zf.read(norm_path))
                ncx_dir = posixpath.dirname(norm_path)
                for nav_point in ncx_root.iter():
                    if _local_name(nav_point.tag) != "navpoint":
                        continue
                    label_txt = ""
                    src_href = ""
                    for sub in nav_point.iter():
                        sl = _local_name(sub.tag)
                        if sl == "text" and sub.text and not label_txt:
                            label_txt = sub.text.strip()
                        elif sl == "content" and not src_href:
                            src_href = str(sub.attrib.get("src") or "").split("#", 1)[0]
                    if label_txt and src_href:
                        target = posixpath.normpath(
                            posixpath.join(ncx_dir, urllib.parse.unquote(src_href))
                        )
                        toc_map.setdefault(target, label_txt)
            elif "html" in mtype:
                nav_root = _parse_xhtml_bytes(zf.read(norm_path))
                nav_dir = posixpath.dirname(norm_path)
                for nav_el in nav_root.iter():
                    if _local_name(nav_el.tag) != "nav":
                        continue
                    for a_el in nav_el.iter():
                        if _local_name(a_el.tag) == "a":
                            href_val = str(a_el.attrib.get("href") or "").split("#", 1)[0]
                            title_txt = "".join(a_el.itertext()).strip()
                            if href_val and title_txt:
                                target = posixpath.normpath(
                                    posixpath.join(nav_dir, urllib.parse.unquote(href_val))
                                )
                                toc_map.setdefault(target, title_txt)
        except Exception:
            continue
    return toc_map


def parse_epub_book(raw_bytes: bytes, filename: str = "book.epub") -> ParsedBook:
    """Parse `.epub` archive in spine reading order, stripping `<rt>` furigana for clean JP translation."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
        names = set(zf.namelist())
        if "META-INF/container.xml" not in names:
            raise ValueError("无效的 EPUB 文件：缺失 META-INF/container.xml")

        container_root = _parse_xhtml_bytes(zf.read("META-INF/container.xml"))
        opf_path = ""
        for el in container_root.iter():
            if _local_name(el.tag) == "rootfile":
                opf_path = str(el.attrib.get("full-path") or "").strip()
                if opf_path:
                    break
        if not opf_path or opf_path not in names:
            raise ValueError("无效的 EPUB 文件：未找到 OPF 描述文件")

        opf_dir = posixpath.dirname(opf_path)
        opf_root = _parse_xhtml_bytes(zf.read(opf_path))

        book_title = Path(filename or "book.epub").stem
        manifest: Dict[str, Tuple[str, str]] = {}
        spine_idrefs: List[str] = []

        for el in opf_root.iter():
            lname = _local_name(el.tag)
            if lname == "title" and el.text and el.text.strip():
                book_title = el.text.strip()
            elif lname == "item":
                item_id = str(el.attrib.get("id") or "")
                href = str(el.attrib.get("href") or "")
                mtype = str(el.attrib.get("media-type") or "")
                if item_id and href:
                    manifest[item_id] = (href, mtype)
            elif lname == "itemref":
                idref = str(el.attrib.get("idref") or "")
                linear = str(el.attrib.get("linear") or "yes").lower()
                if idref and linear != "no":
                    spine_idrefs.append(idref)

        toc_titles = _extract_toc_titles(zf, opf_dir, manifest)
        chapters: List[BookChapter] = []
        seen_archive_paths: set[str] = set()

        for idref in spine_idrefs:
            if idref not in manifest:
                continue
            href, mtype = manifest[idref]
            clean_href = href.split("#", 1)[0]
            if not clean_href:
                continue
            if "html" not in mtype.lower() and not clean_href.lower().endswith(
                (".xhtml", ".html", ".htm")
            ):
                continue
            archive_path = posixpath.normpath(
                posixpath.join(opf_dir, urllib.parse.unquote(clean_href))
            )
            if archive_path not in names or archive_path in seen_archive_paths:
                continue
            seen_archive_paths.add(archive_path)

            xhtml_root = _parse_xhtml_bytes(zf.read(archive_path))
            blocks = _iter_translatable_blocks_with_parents(xhtml_root)
            if not blocks:
                continue

            block_texts = [b[3] for b in blocks]
            joined_jp = "\n\n".join(block_texts)
            non_ws = len(re.findall(r"\S", joined_jp))
            if non_ws == 0:
                continue

            chap_title = toc_titles.get(archive_path, "")
            if not chap_title:
                for _, blk_el, _, blk_txt in blocks[:3]:
                    if _local_name(blk_el.tag) in ("h1", "h2", "h3") and len(blk_txt) <= 60:
                        chap_title = blk_txt.replace("\n", " ").strip()
                        break
            if not chap_title:
                for el in xhtml_root.iter():
                    if _local_name(el.tag) == "title" and el.text and el.text.strip():
                        candidate_t = el.text.strip()
                        if candidate_t != book_title:
                            chap_title = candidate_t
                        break
            if not chap_title:
                first_line = block_texts[0].splitlines()[0].strip()
                chap_title = (
                    first_line[:28]
                    if len(first_line) <= 32
                    else f"第 {len(chapters) + 1} 章"
                )

            chapters.append(
                BookChapter(
                    chapter_index=len(chapters),
                    title=chap_title,
                    jp_text=joined_jp,
                    char_count=non_ws,
                    spine_href=archive_path,
                    block_texts=block_texts,
                )
            )

    return ParsedBook(
        source_type="epub_book",
        filename=Path(filename or "book.epub").name,
        title=book_title,
        encoding="utf-8 (epub)",
        chapters=chapters,
        raw_epub_bytes=raw_bytes,
    )


def parse_book_file(file_path: Path | str) -> ParsedBook:
    """Auto-dispatch `.txt` or `.epub` parser from disk path."""
    path = Path(file_path)
    raw = path.read_bytes()
    if path.suffix.lower() == ".epub":
        return parse_epub_book(raw, filename=path.name)
    return parse_txt_book(raw, filename=path.name)


def align_translations_to_blocks(
    source_blocks: Sequence[str],
    translated_text: str,
) -> List[str]:
    """Align translated chapter prose 1-to-1 back to original XHTML blocks without losing text."""
    k = len(source_blocks)
    if k == 0:
        return []
    cleaned_zh = (translated_text or "").strip()
    if not cleaned_zh:
        return [""] * k
    if k == 1:
        return [cleaned_zh]

    para_blocks = [p.strip() for p in re.split(r"\n{2,}", cleaned_zh) if p.strip()]
    if len(para_blocks) == k:
        return para_blocks

    line_blocks = [ln.strip() for ln in cleaned_zh.splitlines() if ln.strip()]
    if len(line_blocks) == k:
        return line_blocks

    units = para_blocks if len(para_blocks) >= len(line_blocks) else line_blocks
    if not units:
        return [cleaned_zh] + [""] * (k - 1)

    if len(units) > k:
        weights = [max(1, len(b)) for b in source_blocks]
        total_w = sum(weights)
        out: List[str] = []
        cursor = 0
        acc_w = 0
        m = len(units)
        for i in range(k):
            acc_w += weights[i]
            target_end = m if i == k - 1 else max(cursor + 1, round(m * acc_w / total_w))
            target_end = min(target_end, m - (k - 1 - i))
            out.append("\n".join(units[cursor:target_end]))
            cursor = target_end
        return out

    # Split along complete sentence endings without tearing closing quotes `！”` or ellipses `……`
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[。！？…”’])(?![。！？…”’」』])\s*", cleaned_zh)
        if s.strip()
    ]
    if len(sentences) >= k:
        weights = [max(1, len(b)) for b in source_blocks]
        total_w = sum(weights)
        out = []
        cursor = 0
        acc_w = 0
        m = len(sentences)
        for i in range(k):
            acc_w += weights[i]
            target_end = m if i == k - 1 else max(cursor + 1, round(m * acc_w / total_w))
            target_end = min(target_end, m - (k - 1 - i))
            out.append("".join(sentences[cursor:target_end]))
            cursor = target_end
        return out

    padded = list(units) + [""] * (k - len(units))
    return padded[:k]


def _set_element_multiline_text(elem: ET.Element, text: str) -> None:
    """Replace text content of an XHTML block while preserving inline `<img>`/`<svg>` elements and `<br/>`."""
    inline_media = [
        copy.deepcopy(sub)
        for sub in elem
        if _local_name(sub.tag) in ("img", "svg", "image")
    ]
    for m_el in inline_media:
        m_el.tail = None

    preserved_attrib = dict(elem.attrib)
    preserved_tail = elem.tail
    elem.clear()
    elem.attrib.update(preserved_attrib)
    elem.tail = preserved_tail

    lines = (text or "").split("\n")
    ns_prefix = f"{{{XHTML_NS}}}" if elem.tag.startswith("{") else ""

    if inline_media:
        elem.text = ""
        for media_idx, m_el in enumerate(inline_media):
            if media_idx == len(inline_media) - 1:
                m_el.tail = lines[0] if lines else ""
            elem.append(m_el)
    else:
        elem.text = lines[0] if lines else ""

    for extra_line in lines[1:]:
        br = ET.SubElement(elem, f"{ns_prefix}br")
        br.tail = extra_line


def export_txt_content(
    book: ParsedBook,
    translated_chapters: Sequence[TranslatedChapterPayload],
    bilingual: bool = False,
) -> str:
    """Export translated chapters into pure Chinese `.txt` or JP-ZH interleaved bilingual `.txt`."""
    out_sections: List[str] = [f"《{book.title}》"]
    for chap in translated_chapters:
        sec_lines: List[str] = [f"=== {chap.title} ==="]
        if bilingual:
            if chap.bilingual_pairs:
                for jp_seg, zh_seg in chap.bilingual_pairs:
                    jp_clean = jp_seg.strip()
                    zh_clean = zh_seg.strip()
                    if jp_clean and zh_clean:
                        sec_lines.append(jp_clean)
                        sec_lines.append("")
                        sec_lines.append(zh_clean)
                        sec_lines.append("")
                    elif jp_clean:
                        sec_lines.append(jp_clean)
                        sec_lines.append("")
                    elif zh_clean:
                        sec_lines.append(zh_clean)
                        sec_lines.append("")
            else:
                jp_clean = chap.jp_text.strip()
                zh_clean = chap.zh_text.strip()
                if jp_clean:
                    sec_lines.append(jp_clean)
                if jp_clean and zh_clean:
                    sec_lines.append("")
                if zh_clean:
                    sec_lines.append(zh_clean)
        else:
            sec_lines.append(chap.zh_text.strip())
        out_sections.append("\n".join(sec_lines).strip())
    return "\n\n\n".join(out_sections) + "\n"


def _build_minimal_epub_from_chapters(
    book: ParsedBook,
    translated_chapters: Sequence[TranslatedChapterPayload],
    bilingual: bool = False,
) -> bytes:
    """Generate a standards-compliant `.epub` when the input book was `.txt`."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr(
            "META-INF/container.xml",
            (
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
                "  <rootfiles>\n"
                '    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>\n'
                "  </rootfiles>\n"
                "</container>\n"
            ),
            compress_type=zipfile.ZIP_DEFLATED,
        )
        zf.writestr(
            "OEBPS/style.css",
            (
                "body { font-family: serif; line-height: 1.75; margin: 1.2em; }\n"
                "p { margin: 0.45em 0; text-indent: 0; }\n"
                ".acgn-jp { opacity: 0.78; font-size: 0.94em; margin-top: 0.8em; }\n"
                ".acgn-zh { margin-bottom: 0.8em; }\n"
            ),
            compress_type=zipfile.ZIP_DEFLATED,
        )

        manifest_items = [
            '<item id="css" href="style.css" media-type="text/css"/>',
            '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
        ]
        spine_items: List[str] = []
        nav_links: List[str] = []

        for idx, chap in enumerate(translated_chapters):
            fname = f"chap_{idx + 1:03d}.xhtml"
            item_id = f"chap_{idx + 1:03d}"
            manifest_items.append(
                f'<item id="{item_id}" href="{fname}" media-type="application/xhtml+xml"/>'
            )
            spine_items.append(f'<itemref idref="{item_id}"/>')
            safe_title = html.escape(chap.title)
            nav_links.append(f'<li><a href="{fname}">{safe_title}</a></li>')

            p_tags: List[str] = [f"<h2>{safe_title}</h2>"]
            if bilingual and chap.bilingual_pairs:
                for jp_s, zh_s in chap.bilingual_pairs:
                    for ln in jp_s.splitlines():
                        if ln.strip():
                            p_tags.append(f'<p class="acgn-jp">{html.escape(ln.strip())}</p>')
                    for ln in zh_s.splitlines():
                        if ln.strip():
                            p_tags.append(f'<p class="acgn-zh">{html.escape(ln.strip())}</p>')
            else:
                for ln in chap.zh_text.splitlines():
                    if ln.strip():
                        p_tags.append(f"<p>{html.escape(ln.strip())}</p>")

            chap_xhtml = (
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                '<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="zh-CN">\n'
                f"<head><title>{safe_title}</title>"
                '<link rel="stylesheet" type="text/css" href="style.css"/></head>\n'
                "<body>\n" + "\n".join(p_tags) + "\n</body>\n</html>\n"
            )
            zf.writestr(f"OEBPS/{fname}", chap_xhtml, compress_type=zipfile.ZIP_DEFLATED)

        safe_book_title = html.escape(book.title)
        nav_xhtml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">\n'
            f"<head><title>{safe_book_title}</title></head>\n"
            '<body><nav epub:type="toc"><h1>目录</h1><ol>\n'
            + "\n".join(nav_links)
            + "\n</ol></nav></body></html>\n"
        )
        zf.writestr("OEBPS/nav.xhtml", nav_xhtml, compress_type=zipfile.ZIP_DEFLATED)

        opf_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="bookid">\n'
            '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
            '    <dc:identifier id="bookid">urn:uuid:acgn-colab-pro-export</dc:identifier>\n'
            f"    <dc:title>{safe_book_title}</dc:title>\n"
            "    <dc:language>zh-CN</dc:language>\n"
            "  </metadata>\n"
            "  <manifest>\n    "
            + "\n    ".join(manifest_items)
            + "\n  </manifest>\n"
            "  <spine>\n    "
            + "\n    ".join(spine_items)
            + "\n  </spine>\n"
            "</package>\n"
        )
        zf.writestr("OEBPS/content.opf", opf_xml, compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def export_epub_bytes(
    book: ParsedBook,
    translated_chapters: Sequence[TranslatedChapterPayload],
    bilingual: bool = False,
) -> bytes:
    """Export layout-preserving `.epub` (preserving CSS, images, spine & `<ruby>` in bilingual mode)."""
    if not book.raw_epub_bytes:
        return _build_minimal_epub_from_chapters(
            book, translated_chapters, bilingual=bilingual
        )

    by_href: Dict[str, TranslatedChapterPayload] = {}
    chap_by_idx: Dict[int, BookChapter] = {c.chapter_index: c for c in book.chapters}
    for t_chap in translated_chapters:
        orig_chap = chap_by_idx.get(t_chap.chapter_index)
        if orig_chap and orig_chap.spine_href:
            by_href[orig_chap.spine_href] = t_chap

    out_buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(book.raw_epub_bytes), "r") as zin, zipfile.ZipFile(
        out_buf, "w"
    ) as zout:
        infolist = zin.infolist()
        sorted_infos = sorted(
            infolist, key=lambda info: (0 if info.filename == "mimetype" else 1)
        )
        for info in sorted_infos:
            raw_item = zin.read(info.filename)
            if info.filename == "mimetype":
                zout.writestr("mimetype", raw_item, compress_type=zipfile.ZIP_STORED)
                continue

            if info.filename in by_href:
                t_chap = by_href[info.filename]
                xhtml_root = _parse_xhtml_bytes(raw_item)
                blocks = _iter_translatable_blocks_with_parents(xhtml_root)
                aligned = (
                    list(t_chap.block_translations)
                    if len(t_chap.block_translations) == len(blocks)
                    else align_translations_to_blocks(
                        [b[3] for b in blocks], t_chap.zh_text
                    )
                )

                if not bilingual:
                    for (_, blk_el, _, _), zh_line in zip(blocks, aligned):
                        _set_element_multiline_text(blk_el, zh_line)
                else:
                    for (parent_el, blk_el, _, _), zh_line in reversed(
                        list(zip(blocks, aligned))
                    ):
                        if not zh_line.strip():
                            continue
                        ns_prefix = f"{{{XHTML_NS}}}" if blk_el.tag.startswith("{") else ""
                        parent_local = _local_name(parent_el.tag)
                        blk_local = _local_name(blk_el.tag)
                        # Inside <ul>/<ol>, inserting <p> as a sibling of <li> is invalid XHTML;
                        # append <br/><span class="acgn-zh-trans"> inside the <li> instead!
                        if blk_local == "li" or parent_local in ("ul", "ol"):
                            ET.SubElement(blk_el, f"{ns_prefix}br")
                            span_el = ET.SubElement(
                                blk_el,
                                f"{ns_prefix}span",
                                {"class": "acgn-zh-trans"},
                            )
                            lines = zh_line.split("\n")
                            span_el.text = lines[0] if lines else ""
                            for extra_ln in lines[1:]:
                                br = ET.SubElement(span_el, f"{ns_prefix}br")
                                br.tail = extra_ln
                        else:
                            children_now = list(parent_el)
                            try:
                                pos = children_now.index(blk_el)
                            except ValueError:
                                continue
                            zh_el = ET.Element(
                                f"{ns_prefix}p",
                                {"class": "acgn-zh-trans"},
                            )
                            _set_element_multiline_text(zh_el, zh_line)
                            zh_el.tail = "\n"
                            parent_el.insert(pos + 1, zh_el)

                serialized = (
                    '<?xml version="1.0" encoding="UTF-8"?>\n'
                    + ET.tostring(xhtml_root, encoding="unicode", method="xml")
                )
                zout.writestr(
                    info.filename,
                    serialized.encode("utf-8"),
                    compress_type=zipfile.ZIP_DEFLATED,
                )
            else:
                zout.writestr(info, raw_item)

    return out_buf.getvalue()
