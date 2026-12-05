"""Asynchronous chapter-by-chapter book translation scheduler with safe mid-way cancel & export."""

from __future__ import annotations

import asyncio
import dataclasses
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from clients.inference import BaseInferenceClient
from core.book_io import (
    BookChapter,
    ParsedBook,
    TranslatedChapterPayload,
    align_translations_to_blocks,
    export_epub_bytes,
    export_txt_content,
)
from core.chunker import GlossaryEntry
from core.config import DEFAULT_NAMING_POLICY, NamingPolicy, parse_naming_policy
from core.logger import StructuredLogger
from core.timing import log_stage_timings
from core.qc import ChunkTranslationResult
from storage.history_store import TranslationHistoryStore


@dataclasses.dataclass
class BookProgressSnapshot:
    """Thread-safe snapshot of a background or running book translation job."""

    status: str  # "idle" | "running" | "cancelling" | "cancelled" | "completed" | "error"
    book_title: str
    total_selected_chapters: int
    completed_chapters: int
    current_chapter_title: str
    current_chunk_banner: str
    elapsed_sec: float
    history_task_id: Optional[str]
    error_message: str = ""

    def format_markdown(self) -> str:
        if self.status == "idle":
            return "📚 **整书任务状态**：空闲（请先上传 `.txt` 或 `.epub` 并勾选待翻译章节）"
        badge_map = {
            "running": "⚡ 后台翻译进行中",
            "cancelling": "⏳ 正在安全取消（等待当前请求收尾）",
            "cancelled": "⏹️ 已安全取消（已完成章节均已保留，可直接导出）",
            "completed": "✅ 整书所选章节已全部完成",
            "error": f"❌ 翻译异常中断：{self.error_message}",
        }
        badge = badge_map.get(self.status, self.status)
        chap_info = (
            f"当前章节：`{self.current_chapter_title}` ｜ "
            if self.current_chapter_title and self.status == "running"
            else ""
        )
        detail = f"\n\n> {self.current_chunk_banner}" if self.current_chunk_banner else ""
        return (
            f"📚 **{badge}** — 《{self.book_title}》 ｜ "
            f"**章节进度**：`{self.completed_chapters} / {self.total_selected_chapters}` 章 ｜ "
            f"{chap_info}**总耗时**：`{self.elapsed_sec:.1f}s`{detail}"
        )


class BookTranslationRunner:
    """Manages whole-book async translation, per-chapter persistence, safe cancellation, and 4-way export."""

    def __init__(
        self,
        infer_client: BaseInferenceClient,
        history_store: TranslationHistoryStore,
        logger: StructuredLogger,
        export_dir: Path | str,
    ) -> None:
        self.infer_client = infer_client
        self.history_store = history_store
        self.logger = logger
        self.export_dir = Path(export_dir)
        self.export_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._cancel_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        self._book: Optional[ParsedBook] = None
        self._translated_by_idx: Dict[int, TranslatedChapterPayload] = {}
        self._status: str = "idle"
        self._selected_total: int = 0
        self._completed_count: int = 0
        self._current_chapter_title: str = ""
        self._current_chunk_banner: str = ""
        self._start_mono: float = 0.0
        self._final_elapsed: float = 0.0
        self._history_task_id: Optional[str] = None
        self._error_message: str = ""
        self._last_incognito: bool = False
        self._ephemeral_export_dir: Optional[Path] = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._status in ("running", "cancelling")

    def clear_book(self) -> None:
        if self.is_running:
            return
        with self._lock:
            self._book = None
            self._translated_by_idx.clear()
            self._status = "idle"
            self._selected_total = 0
            self._completed_count = 0
            self._current_chapter_title = ""
            self._current_chunk_banner = ""
            self._final_elapsed = 0.0
            self._history_task_id = None
            self._error_message = ""

    def load_book(self, book: ParsedBook) -> None:
        if self.is_running:
            raise RuntimeError("当前有正在运行的整书翻译任务，请先取消或等待完成后再切换书籍")
        with self._lock:
            self._book = book
            self._translated_by_idx.clear()
            self._status = "idle"
            self._selected_total = len(book.chapters)
            self._completed_count = 0
            self._current_chapter_title = ""
            self._current_chunk_banner = ""
            self._final_elapsed = 0.0
            self._history_task_id = None
            self._error_message = ""

    def get_loaded_book(self) -> Optional[ParsedBook]:
        with self._lock:
            return self._book

    def get_completed_chapters(self) -> List[TranslatedChapterPayload]:
        with self._lock:
            return [
                self._translated_by_idx[k]
                for k in sorted(self._translated_by_idx.keys())
            ]

    def cancel(self) -> BookProgressSnapshot:
        """Signal safe cancellation; all finished chapters remain persisted and exportable."""
        with self._lock:
            if self._status == "running":
                self._status = "cancelling"
                self._cancel_event.set()
                self.logger.log("BOOK", "收到用户安全取消信号，正在停止后续章节并保留已译结果")
        return self.get_snapshot()

    def get_snapshot(self) -> BookProgressSnapshot:
        with self._lock:
            elapsed = (
                time.monotonic() - self._start_mono
                if self._status in ("running", "cancelling") and self._start_mono > 0
                else self._final_elapsed
            )
            return BookProgressSnapshot(
                status=self._status,
                book_title=self._book.title if self._book else "",
                total_selected_chapters=self._selected_total,
                completed_chapters=self._completed_count,
                current_chapter_title=self._current_chapter_title,
                current_chunk_banner=self._current_chunk_banner,
                elapsed_sec=max(0.0, elapsed),
                history_task_id=self._history_task_id,
                error_message=self._error_message,
            )

    def _prepare_run_locked(
        self,
        selected_chapter_indices: Optional[Sequence[int]],
        incognito: bool,
    ) -> Tuple[ParsedBook, List[BookChapter]]:
        active_book = self._book
        if active_book is None or not active_book.chapters:
            raise ValueError("尚未加载包含有效正文章节的书籍")
        if self._status in ("running", "cancelling"):
            raise RuntimeError("整书翻译任务已在运行中")

        indices_set = (
            {int(i) for i in selected_chapter_indices}
            if selected_chapter_indices is not None
            else {c.chapter_index for c in active_book.chapters}
        )
        target_chapters: List[BookChapter] = [
            c for c in active_book.chapters if c.chapter_index in indices_set
        ]
        if not target_chapters:
            raise ValueError("请至少勾选 1 个待翻译章节")

        # Always clear previous run results so stale or incognito chapters never leak across runs
        self._translated_by_idx.clear()
        self._cancel_event.clear()
        self._status = "running"
        self._selected_total = len(target_chapters)
        self._completed_count = 0
        self._current_chapter_title = target_chapters[0].title
        self._current_chunk_banner = "准备启动章节队列..."
        self._start_mono = time.monotonic()
        self._final_elapsed = 0.0
        self._history_task_id = None
        self._error_message = ""
        self._last_incognito = bool(incognito)
        return active_book, target_chapters

    async def run_async(
        self,
        *,
        book: Optional[ParsedBook] = None,
        selected_chapter_indices: Optional[Sequence[int]] = None,
        work_id: str = "default",
        work_title: str = "默认通用作品",
        work_glossary: Sequence[GlossaryEntry] = (),
        extra_glossary_text: str = "",
        naming_policy: NamingPolicy | str = DEFAULT_NAMING_POLICY,
        mode: str = "parallel",
        chunk_max_chars: int = 380,
        normalize_quotes: bool = True,
        yuri_pronoun_alert: bool = True,
        incognito: bool = False,
        _prepared: Optional[Tuple[ParsedBook, List[BookChapter]]] = None,
    ) -> BookProgressSnapshot:
        """Execute chapter-by-chapter translation asynchronously."""
        if _prepared is not None:
            active_book, target_chapters = _prepared
        else:
            if book is not None:
                self.load_book(book)
            with self._lock:
                active_book, target_chapters = self._prepare_run_locked(
                    selected_chapter_indices, incognito=bool(incognito)
                )

        policy = parse_naming_policy(naming_policy)
        total_jp_chars = sum(c.char_count for c in target_chapters)
        est_total_chunks = sum(
            max(1, (c.char_count + chunk_max_chars - 1) // chunk_max_chars)
            for c in target_chapters
        )

        task_id = self.history_store.create_book_task(
            source_type=active_book.source_type,
            title=active_book.title,
            work_id=work_id,
            work_title=work_title,
            model_tier=self.infer_client.tier.tier_id,
            naming_policy=policy.value,
            mode=mode,
            normalize_quotes=normalize_quotes,
            yuri_pronoun_alert=yuri_pronoun_alert,
            extra_glossary_text=extra_glossary_text,
            total_chunks=est_total_chunks,
            total_jp_chars=total_jp_chars,
            incognito=incognito,
        )
        with self._lock:
            self._history_task_id = task_id

        self.logger.log(
            "BOOK",
            f"START | source={active_book.source_type} | chapters={len(target_chapters)} | "
            f"total_chars={total_jp_chars} | mode={mode} | policy={policy.value} | incognito={incognito}",
        )

        try:
            for chap in target_chapters:
                if self._cancel_event.is_set():
                    break

                with self._lock:
                    self._current_chapter_title = chap.title
                    self._current_chunk_banner = f"正在切分章节（第 {chap.chapter_index + 1} 章）..."

                last_results: List[Optional[ChunkTranslationResult]] = []
                last_assembled_zh = ""
                chap_cancelled = False

                async for ev in self.infer_client.translate_document_stream_events(
                    raw_jp_text=chap.jp_text,
                    raw_glossary=extra_glossary_text,
                    glossary_entries=work_glossary,
                    naming_policy=policy,
                    mode=mode,
                    chunk_max_chars=chunk_max_chars,
                    normalize_quotes=normalize_quotes,
                    yuri_pronoun_alert=yuri_pronoun_alert,
                    heartbeat_interval_sec=1.5,
                    cancel_event=self._cancel_event,
                ):
                    with self._lock:
                        self._current_chunk_banner = ev.progress_banner
                    last_results = ev.results
                    last_assembled_zh = ev.assembled_text
                    if ev.cancelled:
                        chap_cancelled = True

                if chap_cancelled or self._cancel_event.is_set():
                    break

                clean_chunks: List[ChunkTranslationResult] = [
                    r for r in last_results if r is not None
                ]
                bilingual_pairs: List[Tuple[str, str]] = [
                    (r.src_text, r.text) for r in clean_chunks
                ]
                block_trans = (
                    align_translations_to_blocks(chap.block_texts, last_assembled_zh)
                    if chap.block_texts
                    else []
                )
                payload = TranslatedChapterPayload(
                    chapter_index=chap.chapter_index,
                    title=chap.title,
                    jp_text=chap.jp_text,
                    zh_text=last_assembled_zh,
                    bilingual_pairs=bilingual_pairs,
                    block_translations=block_trans,
                )

                elapsed_so_far = time.monotonic() - self._start_mono
                persistence_started = time.perf_counter()
                self.history_store.save_book_chapter_progress(
                    task_id=task_id,
                    chapter_index=chap.chapter_index,
                    chapter_title=chap.title,
                    chunks=clean_chunks,
                    elapsed_sec=elapsed_so_far,
                    status="running",
                    incognito=incognito,
                )
                log_stage_timings(self.logger, {"persistence": time.perf_counter() - persistence_started},
                                  chunks=len(clean_chunks))

                with self._lock:
                    self._translated_by_idx[chap.chapter_index] = payload
                    self._completed_count += 1

                self.logger.log(
                    "BOOK",
                    f"CHAPTER_DONE | idx={chap.chapter_index + 1} | "
                    f"done={self._completed_count}/{self._selected_total} | "
                    f"chunks={len(clean_chunks)} | elapsed={elapsed_so_far:.2f}s",
                )

            total_elapsed = time.monotonic() - self._start_mono
            was_cancelled = self._cancel_event.is_set()
            final_status = "cancelled" if was_cancelled else "completed"
            self.history_store.finalize_book_task(
                task_id=task_id,
                status=final_status,
                elapsed_sec=total_elapsed,
                incognito=incognito,
            )
            with self._lock:
                self._final_elapsed = total_elapsed
                self._status = final_status
                self._current_chapter_title = ""
                if was_cancelled:
                    self._current_chunk_banner = (
                        f"已安全终止，保留已完成 {self._completed_count} 章译文。"
                    )
                else:
                    self._current_chunk_banner = (
                        f"所选 {self._completed_count} 章全部翻译并校验完毕。"
                    )
            self.logger.log(
                "BOOK",
                f"FINISH | status={final_status} | completed_chapters={self._completed_count}/{self._selected_total} | "
                f"elapsed={total_elapsed:.2f}s",
            )
        except Exception as exc:
            total_elapsed = time.monotonic() - self._start_mono
            self.history_store.finalize_book_task(
                task_id=task_id,
                status="partial",
                elapsed_sec=total_elapsed,
                incognito=incognito,
            )
            with self._lock:
                self._final_elapsed = total_elapsed
                self._status = "error"
                self._error_message = f"{exc.__class__.__name__}: {exc}"
            # Privacy redline: log only exception class name to app_events.log, never raw message
            self.logger.log("ERROR", f"BOOK_PIPELINE | exc={exc.__class__.__name__}")
            raise

        return self.get_snapshot()

    def start_background(self, **kwargs: object) -> BookProgressSnapshot:
        """Validate synchronously, mark `running` under lock, and execute `run_async` on a daemon thread."""
        selected = kwargs.get("selected_chapter_indices")
        incog = bool(kwargs.get("incognito", False))
        with self._lock:
            prepared = self._prepare_run_locked(
                selected_chapter_indices=selected,  # type: ignore[arg-type]
                incognito=incog,
            )

        run_kwargs = dict(kwargs)
        run_kwargs["_prepared"] = prepared

        def _thread_entry() -> None:
            try:
                asyncio.run(self.run_async(**run_kwargs))  # type: ignore[arg-type]
            except Exception:
                pass

        self._worker_thread = threading.Thread(
            target=_thread_entry,
            name="acgn-book-runner",
            daemon=True,
        )
        self._worker_thread.start()
        return self.get_snapshot()

    def export_bytes(self, fmt: str) -> Tuple[str, str, bytes]:
        """Build exported book payload purely in memory: `(filename, mime_type, raw_bytes)`."""
        export_started = time.perf_counter()

        def _result(filename: str, mime: str, payload: bytes) -> Tuple[str, str, bytes]:
            log_stage_timings(self.logger, {"export": time.perf_counter() - export_started}, bytes=len(payload))
            return filename, mime, payload

        with self._lock:
            book = self._book
            completed = self.get_completed_chapters()
        if book is None or not completed:
            raise ValueError("当前尚无已完成的翻译章节可供导出")

        raw_stem = Path(book.filename).stem if book.filename else book.title
        safe_stem = re.sub(r'[\\/:*?"<>|\s]+', "_", raw_stem).strip("_") or "book"
        model_tag = re.sub(
            r'[\\/:*?"<>|\s]+', "_", str(self.infer_client.tier.tier_id or "model")
        ).strip("_") or "model"

        if fmt == "zh_txt":
            content = export_txt_content(book, completed, bilingual=False)
            return _result(
                f"{safe_stem}_{model_tag}_CN.txt",
                "text/plain; charset=utf-8",
                content.encode("utf-8"),
            )

        if fmt == "bi_txt":
            content = export_txt_content(book, completed, bilingual=True)
            return _result(
                f"{safe_stem}_{model_tag}_CNJP.txt",
                "text/plain; charset=utf-8",
                content.encode("utf-8"),
            )

        if fmt == "zh_epub":
            payload = export_epub_bytes(book, completed, bilingual=False)
            return _result(f"{safe_stem}_{model_tag}_CN.epub", "application/epub+zip", payload)

        if fmt == "bi_epub":
            payload = export_epub_bytes(book, completed, bilingual=True)
            return _result(f"{safe_stem}_{model_tag}_CNJP.epub", "application/epub+zip", payload)

        raise ValueError(f"不支持的导出格式: {fmt}")

    def export_to_storage(self, fmt: str, incognito: Optional[bool] = None) -> Path:
        """Persist exported file to Drive/local `export_dir`; blocks disk write in incognito mode."""
        with self._lock:
            is_incog = self._last_incognito or bool(incognito)
        if is_incog:
            raise PermissionError(
                "当前处于无痕模式，禁止写入云盘/本地持久化目录；请改用「浏览器直链下载」"
            )
        filename, _, payload = self.export_bytes(fmt)
        persistence_started = time.perf_counter()
        self.export_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.export_dir / filename
        out_path.write_bytes(payload)
        log_stage_timings(self.logger, {"persistence": time.perf_counter() - persistence_started}, bytes=len(payload))
        return out_path

    def export_file(self, fmt: str, incognito: Optional[bool] = None) -> Path:
        """Export completed chapters to disk (`zh_txt` | `bi_txt` | `zh_epub` | `bi_epub`)."""
        with self._lock:
            use_ephemeral = self._last_incognito or bool(incognito)
            if use_ephemeral:
                if self._ephemeral_export_dir is None or not self._ephemeral_export_dir.exists():
                    self._ephemeral_export_dir = Path(
                        tempfile.mkdtemp(prefix="acgn_incognito_export_")
                    )
                target_dir = self._ephemeral_export_dir
            else:
                target_dir = self.export_dir

        filename, _, payload = self.export_bytes(fmt)
        target_dir.mkdir(parents=True, exist_ok=True)
        out_path = target_dir / filename
        out_path.write_bytes(payload)
        return out_path
