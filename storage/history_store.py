"""SQLite translation history store supporting bilingual reload, chunk sync, physical purge, and incognito."""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import datetime
import json
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

from core.qc import ChunkTranslationResult


def _now_str() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _summarize_flags(flags_iter: Sequence[Sequence[str]]) -> str:
    flat: List[str] = []
    for item in flags_iter:
        flat.extend(item)
    if not flat:
        return "clean"
    counter = collections.Counter(flat)
    return ",".join(f"{k}:{v}" for k, v in sorted(counter.items()))


@dataclasses.dataclass
class HistoryChunkRecord:
    """Persisted bilingual chunk record inside a history task."""

    chapter_index: int
    chapter_title: str
    chunk_index: int
    jp_text: str
    zh_text: str
    trailing_sep: str
    prev_jp_context: str
    matched_terms: int
    elapsed_sec: float
    tok_per_sec: float
    retried: bool
    flags: List[str]

    def to_chunk_result(self) -> ChunkTranslationResult:
        return ChunkTranslationResult(
            index=self.chunk_index,
            src_chars=len(self.jp_text),
            matched_terms=self.matched_terms,
            text=self.zh_text,
            trailing_sep=self.trailing_sep,
            elapsed_sec=self.elapsed_sec,
            prompt_tokens=0,
            completion_tokens=0,
            tok_per_sec=self.tok_per_sec,
            retried=self.retried,
            flags=list(self.flags),
            src_text=self.jp_text,
            prev_jp_context=self.prev_jp_context,
        )


@dataclasses.dataclass
class HistoryTaskSummary:
    """Lightweight summary row for History list display."""

    task_id: str
    created_at: str
    updated_at: str
    source_type: str
    title: str
    work_id: str
    work_title: str
    model_tier: str
    naming_policy: str
    mode: str
    status: str
    total_chunks: int
    completed_chunks: int
    total_jp_chars: int
    elapsed_sec: float
    flags_summary: str


@dataclasses.dataclass
class HistoryTaskDetail:
    """Full persisted task metadata + ordered bilingual chunk records."""

    summary: HistoryTaskSummary
    normalize_quotes: bool
    yuri_pronoun_alert: bool
    extra_glossary_text: str
    source_jp_text: str
    assembled_zh_text: str
    chunks: List[HistoryChunkRecord]


class TranslationHistoryStore:
    """Google-Drive-safe SQLite store (`journal_mode=TRUNCATE`, `VACUUM` on delete/clear)."""

    def __init__(self, storage_root: Path | str, db_filename: str = "history.sqlite3") -> None:
        self.root = Path(storage_root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / db_filename
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        # Avoid WAL shared-memory mmap issues on Google Drive FUSE mounts
        conn.execute("PRAGMA journal_mode = TRUNCATE;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    @contextlib.contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._session() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS translation_tasks (
                    task_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    work_id TEXT NOT NULL,
                    work_title TEXT NOT NULL,
                    model_tier TEXT NOT NULL,
                    naming_policy TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    normalize_quotes INTEGER NOT NULL DEFAULT 1,
                    yuri_pronoun_alert INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'completed',
                    total_chunks INTEGER NOT NULL DEFAULT 0,
                    completed_chunks INTEGER NOT NULL DEFAULT 0,
                    total_jp_chars INTEGER NOT NULL DEFAULT 0,
                    elapsed_sec REAL NOT NULL DEFAULT 0.0,
                    flags_summary TEXT NOT NULL DEFAULT 'clean',
                    extra_glossary_text TEXT NOT NULL DEFAULT '',
                    source_jp_text TEXT NOT NULL DEFAULT '',
                    assembled_zh_text TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS translation_chunks (
                    task_id TEXT NOT NULL,
                    chapter_index INTEGER NOT NULL DEFAULT 0,
                    chapter_title TEXT NOT NULL DEFAULT '',
                    chunk_index INTEGER NOT NULL,
                    jp_text TEXT NOT NULL,
                    zh_text TEXT NOT NULL,
                    trailing_sep TEXT NOT NULL DEFAULT '',
                    prev_jp_context TEXT NOT NULL DEFAULT '',
                    matched_terms INTEGER NOT NULL DEFAULT 0,
                    elapsed_sec REAL NOT NULL DEFAULT 0.0,
                    tok_per_sec REAL NOT NULL DEFAULT 0.0,
                    retried INTEGER NOT NULL DEFAULT 0,
                    flags_json TEXT NOT NULL DEFAULT '[]',
                    PRIMARY KEY (task_id, chapter_index, chunk_index),
                    FOREIGN KEY (task_id) REFERENCES translation_tasks(task_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_tasks_updated_at
                ON translation_tasks(updated_at DESC);
                """
            )

    def record_quick_task(
        self,
        *,
        title: str,
        work_id: str,
        work_title: str,
        model_tier: str,
        naming_policy: str,
        mode: str,
        normalize_quotes: bool,
        yuri_pronoun_alert: bool,
        extra_glossary_text: str,
        source_jp_text: str,
        assembled_zh_text: str,
        chunks: Sequence[ChunkTranslationResult],
        elapsed_sec: float,
        incognito: bool = False,
    ) -> Optional[str]:
        """Persist a completed quick-translate session (no-op returning `None` when `incognito=True`)."""
        if incognito:
            return None

        task_id = f"q_{uuid.uuid4().hex[:12]}"
        now = _now_str()
        total_jp_chars = sum(c.src_chars for c in chunks)
        flags_summary = _summarize_flags([c.flags for c in chunks])
        clean_title = (title or "").strip() or f"快翻记录 ({total_jp_chars}字)"

        with self._lock, self._session() as conn:
            conn.execute(
                """
                INSERT INTO translation_tasks (
                    task_id, created_at, updated_at, source_type, title,
                    work_id, work_title, model_tier, naming_policy, mode,
                    normalize_quotes, yuri_pronoun_alert, status,
                    total_chunks, completed_chunks, total_jp_chars,
                    elapsed_sec, flags_summary, extra_glossary_text,
                    source_jp_text, assembled_zh_text
                ) VALUES (?, ?, ?, 'quick', ?, ?, ?, ?, ?, ?, ?, ?, 'completed', ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    now,
                    now,
                    clean_title,
                    work_id,
                    work_title,
                    model_tier,
                    naming_policy,
                    mode,
                    int(bool(normalize_quotes)),
                    int(bool(yuri_pronoun_alert)),
                    len(chunks),
                    len(chunks),
                    total_jp_chars,
                    float(elapsed_sec),
                    flags_summary,
                    extra_glossary_text or "",
                    source_jp_text or "",
                    assembled_zh_text or "",
                ),
            )
            conn.executemany(
                """
                INSERT INTO translation_chunks (
                    task_id, chapter_index, chapter_title, chunk_index,
                    jp_text, zh_text, trailing_sep, prev_jp_context,
                    matched_terms, elapsed_sec, tok_per_sec, retried, flags_json
                ) VALUES (?, 0, '', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        task_id,
                        int(c.index),
                        c.src_text,
                        c.text,
                        c.trailing_sep,
                        c.prev_jp_context,
                        int(c.matched_terms),
                        float(c.elapsed_sec),
                        float(c.tok_per_sec),
                        int(bool(c.retried)),
                        json.dumps(list(c.flags), ensure_ascii=False),
                    )
                    for c in chunks
                ],
            )
        return task_id

    def create_book_task(
        self,
        *,
        source_type: str,
        title: str,
        work_id: str,
        work_title: str,
        model_tier: str,
        naming_policy: str,
        mode: str,
        normalize_quotes: bool,
        yuri_pronoun_alert: bool,
        extra_glossary_text: str,
        total_chunks: int,
        total_jp_chars: int,
        incognito: bool = False,
    ) -> Optional[str]:
        """Initialize an incremental book translation task row."""
        if incognito:
            return None
        task_id = f"b_{uuid.uuid4().hex[:12]}"
        now = _now_str()
        with self._lock, self._session() as conn:
            conn.execute(
                """
                INSERT INTO translation_tasks (
                    task_id, created_at, updated_at, source_type, title,
                    work_id, work_title, model_tier, naming_policy, mode,
                    normalize_quotes, yuri_pronoun_alert, status,
                    total_chunks, completed_chunks, total_jp_chars,
                    elapsed_sec, flags_summary, extra_glossary_text,
                    source_jp_text, assembled_zh_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', ?, 0, ?, 0.0, 'clean', ?, '', '')
                """,
                (
                    task_id,
                    now,
                    now,
                    source_type,
                    title,
                    work_id,
                    work_title,
                    model_tier,
                    naming_policy,
                    mode,
                    int(bool(normalize_quotes)),
                    int(bool(yuri_pronoun_alert)),
                    int(total_chunks),
                    int(total_jp_chars),
                    extra_glossary_text or "",
                ),
            )
        return task_id

    def save_book_chapter_progress(
        self,
        *,
        task_id: Optional[str],
        chapter_index: int,
        chapter_title: str,
        chunks: Sequence[ChunkTranslationResult],
        elapsed_sec: float,
        status: str = "running",
        incognito: bool = False,
    ) -> None:
        """Persist one finished chapter immediately so mid-book cancel never loses translated chapters."""
        if incognito or not task_id:
            return
        now = _now_str()
        with self._lock, self._session() as conn:
            conn.execute(
                "DELETE FROM translation_chunks WHERE task_id = ? AND chapter_index = ?",
                (task_id, int(chapter_index)),
            )
            conn.executemany(
                """
                INSERT INTO translation_chunks (
                    task_id, chapter_index, chapter_title, chunk_index,
                    jp_text, zh_text, trailing_sep, prev_jp_context,
                    matched_terms, elapsed_sec, tok_per_sec, retried, flags_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        task_id,
                        int(chapter_index),
                        chapter_title or "",
                        int(c.index),
                        c.src_text,
                        c.text,
                        c.trailing_sep,
                        c.prev_jp_context,
                        int(c.matched_terms),
                        float(c.elapsed_sec),
                        float(c.tok_per_sec),
                        int(bool(c.retried)),
                        json.dumps(list(c.flags), ensure_ascii=False),
                    )
                    for c in chunks
                ],
            )
            self._recompute_task_aggregates_unlocked(
                conn, task_id, elapsed_sec=elapsed_sec, status=status, updated_at=now
            )

    def finalize_book_task(
        self,
        *,
        task_id: Optional[str],
        status: str,
        elapsed_sec: float,
        incognito: bool = False,
    ) -> None:
        if incognito or not task_id:
            return
        with self._lock, self._session() as conn:
            self._recompute_task_aggregates_unlocked(
                conn,
                task_id,
                elapsed_sec=elapsed_sec,
                status=status,
                updated_at=_now_str(),
            )

    def update_single_chunk(
        self,
        *,
        task_id: Optional[str],
        chunk_index: int,
        updated_chunk: ChunkTranslationResult,
        chapter_index: int = 0,
        incognito: bool = False,
    ) -> bool:
        """Update one re-translated or manually edited chunk and sync assembled document text."""
        if incognito or not task_id:
            return False
        now = _now_str()
        with self._lock, self._session() as conn:
            cur = conn.execute(
                """
                UPDATE translation_chunks
                SET zh_text = ?,
                    matched_terms = ?,
                    elapsed_sec = ?,
                    tok_per_sec = ?,
                    retried = ?,
                    flags_json = ?
                WHERE task_id = ? AND chapter_index = ? AND chunk_index = ?
                """,
                (
                    updated_chunk.text,
                    int(updated_chunk.matched_terms),
                    float(updated_chunk.elapsed_sec),
                    float(updated_chunk.tok_per_sec),
                    int(bool(updated_chunk.retried)),
                    json.dumps(list(updated_chunk.flags), ensure_ascii=False),
                    task_id,
                    int(chapter_index),
                    int(chunk_index),
                ),
            )
            if cur.rowcount == 0:
                return False
            self._recompute_task_aggregates_unlocked(conn, task_id, updated_at=now)
            return True

    def _recompute_task_aggregates_unlocked(
        self,
        conn: sqlite3.Connection,
        task_id: str,
        elapsed_sec: Optional[float] = None,
        status: Optional[str] = None,
        updated_at: Optional[str] = None,
    ) -> None:
        rows = conn.execute(
            """
            SELECT chapter_index, chapter_title, chunk_index, jp_text, zh_text, trailing_sep, flags_json
            FROM translation_chunks
            WHERE task_id = ?
            ORDER BY chapter_index ASC, chunk_index ASC
            """,
            (task_id,),
        ).fetchall()

        completed_chunks = len(rows)
        all_flags: List[List[str]] = []
        zh_parts: List[str] = []
        jp_parts: List[str] = []
        last_chap: Optional[int] = None

        for idx, r in enumerate(rows):
            chap_idx = int(r["chapter_index"])
            chap_title = str(r["chapter_title"] or "").strip()
            jp_seg = str(r["jp_text"])
            zh_seg = str(r["zh_text"])
            if last_chap is not None and chap_idx != last_chap:
                zh_parts.append("\n\n")
                jp_parts.append("\n\n")
            if chap_title and chap_idx != last_chap:
                first_jp_line = jp_seg.lstrip().splitlines()[0].strip() if jp_seg.strip() else ""
                if first_jp_line != chap_title:
                    zh_parts.append(f"【{chap_title}】\n")
                    jp_parts.append(f"【{chap_title}】\n")
            last_chap = chap_idx

            sep = str(r["trailing_sep"] or ("\n" if idx < completed_chunks - 1 else ""))
            zh_parts.append(zh_seg)
            zh_parts.append(sep)
            jp_parts.append(jp_seg)
            jp_parts.append(sep)
            try:
                all_flags.append(list(json.loads(r["flags_json"] or "[]")))
            except Exception:
                all_flags.append([])

        assembled_zh = "".join(zh_parts).strip("\n")
        assembled_jp = "".join(jp_parts).strip("\n")
        flags_summary = _summarize_flags(all_flags)
        ts = updated_at or _now_str()

        cur_meta = conn.execute(
            "SELECT total_chunks, status FROM translation_tasks WHERE task_id = ?",
            (task_id,),
        ).fetchone()
        existing_total = int(cur_meta["total_chunks"]) if cur_meta is not None else completed_chunks
        eff_status = status if status is not None else (str(cur_meta["status"]) if cur_meta is not None else "completed")
        resolved_total = (
            completed_chunks
            if eff_status == "completed"
            else max(existing_total, completed_chunks)
        )

        fields: Dict[str, Any] = {
            "updated_at": ts,
            "total_chunks": resolved_total,
            "completed_chunks": completed_chunks,
            "flags_summary": flags_summary,
            "assembled_zh_text": assembled_zh,
            "source_jp_text": assembled_jp,
        }
        if elapsed_sec is not None:
            fields["elapsed_sec"] = float(elapsed_sec)
        if status is not None:
            fields["status"] = status

        set_sql = ", ".join(f"{col} = ?" for col in fields.keys())
        conn.execute(
            f"UPDATE translation_tasks SET {set_sql} WHERE task_id = ?",
            (*fields.values(), task_id),
        )

    def list_tasks(self, limit: int = 100) -> List[HistoryTaskSummary]:
        with self._lock, self._session() as conn:
            rows = conn.execute(
                """
                SELECT task_id, created_at, updated_at, source_type, title,
                       work_id, work_title, model_tier, naming_policy, mode,
                       status, total_chunks, completed_chunks, total_jp_chars,
                       elapsed_sec, flags_summary
                FROM translation_tasks
                ORDER BY updated_at DESC, created_at DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [
            HistoryTaskSummary(
                task_id=str(r["task_id"]),
                created_at=str(r["created_at"]),
                updated_at=str(r["updated_at"]),
                source_type=str(r["source_type"]),
                title=str(r["title"]),
                work_id=str(r["work_id"]),
                work_title=str(r["work_title"]),
                model_tier=str(r["model_tier"]),
                naming_policy=str(r["naming_policy"]),
                mode=str(r["mode"]),
                status=str(r["status"]),
                total_chunks=int(r["total_chunks"]),
                completed_chunks=int(r["completed_chunks"]),
                total_jp_chars=int(r["total_jp_chars"]),
                elapsed_sec=float(r["elapsed_sec"]),
                flags_summary=str(r["flags_summary"]),
            )
            for r in rows
        ]

    def get_task_detail(self, task_id: str) -> Optional[HistoryTaskDetail]:
        if not task_id:
            return None
        with self._lock, self._session() as conn:
            t_row = conn.execute(
                "SELECT * FROM translation_tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if t_row is None:
                return None
            c_rows = conn.execute(
                """
                SELECT * FROM translation_chunks
                WHERE task_id = ?
                ORDER BY chapter_index ASC, chunk_index ASC
                """,
                (task_id,),
            ).fetchall()

        summary = HistoryTaskSummary(
            task_id=str(t_row["task_id"]),
            created_at=str(t_row["created_at"]),
            updated_at=str(t_row["updated_at"]),
            source_type=str(t_row["source_type"]),
            title=str(t_row["title"]),
            work_id=str(t_row["work_id"]),
            work_title=str(t_row["work_title"]),
            model_tier=str(t_row["model_tier"]),
            naming_policy=str(t_row["naming_policy"]),
            mode=str(t_row["mode"]),
            status=str(t_row["status"]),
            total_chunks=int(t_row["total_chunks"]),
            completed_chunks=int(t_row["completed_chunks"]),
            total_jp_chars=int(t_row["total_jp_chars"]),
            elapsed_sec=float(t_row["elapsed_sec"]),
            flags_summary=str(t_row["flags_summary"]),
        )
        chunks: List[HistoryChunkRecord] = []
        for r in c_rows:
            try:
                parsed_flags = list(json.loads(r["flags_json"] or "[]"))
            except Exception:
                parsed_flags = []
            chunks.append(
                HistoryChunkRecord(
                    chapter_index=int(r["chapter_index"]),
                    chapter_title=str(r["chapter_title"] or ""),
                    chunk_index=int(r["chunk_index"]),
                    jp_text=str(r["jp_text"]),
                    zh_text=str(r["zh_text"]),
                    trailing_sep=str(r["trailing_sep"]),
                    prev_jp_context=str(r["prev_jp_context"]),
                    matched_terms=int(r["matched_terms"]),
                    elapsed_sec=float(r["elapsed_sec"]),
                    tok_per_sec=float(r["tok_per_sec"]),
                    retried=bool(r["retried"]),
                    flags=parsed_flags,
                )
            )
        return HistoryTaskDetail(
            summary=summary,
            normalize_quotes=bool(t_row["normalize_quotes"]),
            yuri_pronoun_alert=bool(t_row["yuri_pronoun_alert"]),
            extra_glossary_text=str(t_row["extra_glossary_text"] or ""),
            source_jp_text=str(t_row["source_jp_text"] or ""),
            assembled_zh_text=str(t_row["assembled_zh_text"] or ""),
            chunks=chunks,
        )

    def delete_task(self, task_id: str) -> bool:
        """Delete a single history record and VACUUM SQLite pages to purge deleted text."""
        if not task_id:
            return False
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    cur = conn.execute(
                        "DELETE FROM translation_tasks WHERE task_id = ?",
                        (task_id,),
                    )
                    deleted = cur.rowcount > 0
                if deleted:
                    conn.execute("VACUUM;")
                return deleted
            finally:
                conn.close()

    def clear_all_tasks(self) -> int:
        """Delete ALL history records and VACUUM SQLite pages to physically erase text."""
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    cur = conn.execute("DELETE FROM translation_tasks;")
                    conn.execute("DELETE FROM translation_chunks;")
                    removed = cur.rowcount
                conn.execute("VACUUM;")
                return removed
            finally:
                conn.close()
