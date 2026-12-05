"""Unified async streaming inference clients: LlamaServerClient (Colab) & MockInferenceClient (offline)."""

from __future__ import annotations

import abc
import asyncio
import collections
import contextvars
import dataclasses
import json
import re
import threading
import time
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, Sequence, Tuple

from core.chunker import (
    DocumentNameRegistry,
    GlossaryEntry,
    RestoreResult,
    TextChunk,
    build_document_name_registry,
    extract_tail_context,
    mask_plan_occurrences,
    merge_glossaries,
    parse_glossary,
    resolve_chunk_glossary,
    restore_placeholders_detailed,
    split_japanese_text,
)
from core.config import (
    DECODE_BASELINE,
    DEFAULT_NAMING_POLICY,
    DecodeConfig,
    ModelTierSpec,
    NamingPolicy,
    parse_naming_policy,
)
from core.logger import StructuredLogger
from core.timing import log_stage_timings
from core.prompts import build_chat_messages
from core.qc import (
    ChunkTranslationResult,
    compute_chunk_max_tokens,
    evaluate_qc_flags,
    postprocess_chunk_text,
    sanitize_model_output,
)


_QUEUE_WAIT_SECONDS = contextvars.ContextVar("queue_wait_seconds", default=0.0)


@dataclasses.dataclass
class DocumentStreamEvent:
    """Structured streaming update emitted during document/chapter translation."""

    progress_banner: str
    assembled_text: str
    results: List[Optional[ChunkTranslationResult]]
    done: bool = False
    cancelled: bool = False


class BaseInferenceClient(abc.ABC):
    """Abstract async inference client supporting parallel/serial streaming, heartbeat, and single-chunk retune."""

    is_mock: bool = False

    def __init__(
        self,
        tier: ModelTierSpec,
        logger: StructuredLogger,
        decode_cfg: DecodeConfig = DECODE_BASELINE,
        metrics_probe: Optional[Callable[[], Tuple[int, int, int, bool]]] = None,
    ) -> None:
        self.tier = tier
        self.logger = logger
        self.decode_cfg = decode_cfg
        self.metrics_probe = metrics_probe
        self._active_lock = threading.Lock()
        self.active_requests: int = 0
        self.last_inference_mono: float = time.monotonic()

    def _mark_request_start(self) -> None:
        with self._active_lock:
            self.active_requests += 1
            self.last_inference_mono = time.monotonic()

    def _mark_request_end(self) -> None:
        with self._active_lock:
            self.active_requests = max(0, self.active_requests - 1)
            self.last_inference_mono = time.monotonic()

    @abc.abstractmethod
    async def _raw_chat_completion(
        self,
        session: Any,
        messages: List[Dict[str, str]],
        temperature: float,
        top_p: float,
        frequency_penalty: float,
        max_tokens: int,
    ) -> Tuple[str, int, int, float]:
        """Execute one chat completion request returning (sanitized_text, prompt_tok, comp_tok, tok_per_sec)."""

    def _create_session_context(self) -> Any:
        """Optional async context manager for HTTP connection pooling."""
        return _NullAsyncContext()

    async def translate_single_chunk(
        self,
        session: Any,
        chunk: TextChunk,
        glossary: Sequence[GlossaryEntry],
        prev_zh_context: str = "",
        naming_policy: NamingPolicy | str = DEFAULT_NAMING_POLICY,
        normalize_quotes: bool = True,
        yuri_pronoun_alert: bool = True,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        allow_retry: bool = True,
        registry: Optional[DocumentNameRegistry] = None,
    ) -> ChunkTranslationResult:
        preprocess_started = time.perf_counter()
        policy = parse_naming_policy(naming_policy)
        plan = resolve_chunk_glossary(
            chunk.text, glossary, naming_policy=policy, registry=registry
        )
        mask_res = mask_plan_occurrences(chunk.text, plan)
        masked_chunk_text = mask_res.masked_text
        prompt_glossary = mask_res.prompt_glossary
        placeholder_pairs = mask_res.placeholder_pairs
        expected_counts = mask_res.expected_counts
        literal_tokens = mask_res.literal_tokens
        soft_spans = plan.soft_protected_spans
        max_tokens = compute_chunk_max_tokens(chunk.text)
        preprocess_sec = time.perf_counter() - preprocess_started
        inference_sec = qc_sec = retry_sec = 0.0
        t_chunk_start = time.perf_counter()

        def _placeholder_integrity_penalty(flags: Sequence[str]) -> int:
            pen = 0
            if "placeholder_missing" in flags:
                pen += 2
            if "placeholder_count_mismatch" in flags:
                pen += 1
            return pen

        def _output_rank(text: str, flags: Sequence[str]) -> Tuple[int, int, int]:
            availability = 2 if not text.strip() else int("refusal_suspected" in flags)
            return availability, _placeholder_integrity_penalty(flags), len(flags)

        def _restore_and_qc(raw_output: str) -> Tuple[RestoreResult, List[str]]:
            nonlocal qc_sec
            started = time.perf_counter()
            restored = restore_placeholders_detailed(
                raw_output, placeholder_pairs, expected_counts=expected_counts,
                literal_tokens=literal_tokens, allow_verbatim=self.is_mock,
            )
            flags = evaluate_qc_flags(
                chunk.text, restored.text, protected_spans=soft_spans,
                protected_intervals=restored.restored_spans,
            )
            if restored.missing_tokens:
                flags.append("placeholder_missing")
            if restored.extra_tokens or restored.unknown_tokens:
                flags.append("placeholder_count_mismatch")
            qc_sec += time.perf_counter() - started
            return restored, flags

        def _log_phases(attempts: int, postprocess_sec: float = 0.0) -> None:
            log_stage_timings(self.logger, {
                "preprocess": preprocess_sec, "queue": _QUEUE_WAIT_SECONDS.get(),
                "inference": inference_sec, "qc": qc_sec, "retry": retry_sec,
                "postprocess": postprocess_sec,
            }, chunk=chunk.index + 1, attempts=attempts)

        async def _infer_once(messages: List[Dict[str, str]], temp: float, top: float, penalty: float, attempt: int):
            nonlocal inference_sec, retry_sec
            started = time.perf_counter()
            try:
                response = await self._raw_chat_completion(
                    session=session, messages=messages, temperature=temp, top_p=top,
                    frequency_penalty=penalty, max_tokens=max_tokens,
                )
            except BaseException:
                inference_sec += time.perf_counter() - started
                if attempt == 2:
                    retry_sec = time.perf_counter() - retry_started
                _log_phases(attempt)
                raise
            inference_sec += time.perf_counter() - started
            return response

        temp_1 = self.decode_cfg.temperature if temperature is None else float(temperature)
        top_p_1 = self.decode_cfg.top_p if top_p is None else float(top_p)
        freq_1 = (
            self.decode_cfg.frequency_penalty
            if frequency_penalty is None
            else float(frequency_penalty)
        )

        prompt_started = time.perf_counter()
        msgs_1 = build_chat_messages(
            family=self.tier.family,
            chunk_text=masked_chunk_text,
            matched_glossary=prompt_glossary,
            prev_jp_context=chunk.prev_jp_context,
            prev_zh_context=prev_zh_context,
            naming_policy=policy,
        )
        preprocess_sec += time.perf_counter() - prompt_started
        raw_out_1, p_tok_1, c_tok_1, tps_1 = await _infer_once(msgs_1, temp_1, top_p_1, freq_1, 1)
        if prev_zh_context and len(prev_zh_context) >= 12 and raw_out_1.startswith(prev_zh_context):
            raw_out_1 = raw_out_1[len(prev_zh_context) :].lstrip()
        res_1, qc_flags_1 = _restore_and_qc(raw_out_1)
        out_1 = res_1.text

        chosen_out = out_1
        chosen_restored_spans = res_1.restored_spans
        total_p_tok = p_tok_1
        total_c_tok = c_tok_1
        chosen_tps = tps_1
        chosen_flags = list(qc_flags_1)
        retried = False

        if qc_flags_1 and allow_retry:
            retried = True
            retry_started = time.perf_counter()
            prompt_started = time.perf_counter()
            msgs_2 = build_chat_messages(
                family=self.tier.family,
                chunk_text=masked_chunk_text,
                matched_glossary=prompt_glossary,
                prev_jp_context="",
                prev_zh_context="",
                naming_policy=policy,
            )
            preprocess_sec += time.perf_counter() - prompt_started
            raw_out_2, p_tok_2, c_tok_2, tps_2 = await _infer_once(
                msgs_2, self.decode_cfg.retry_temperature, self.decode_cfg.retry_top_p,
                self.decode_cfg.retry_frequency_penalty, 2,
            )
            res_2, qc_flags_2 = _restore_and_qc(raw_out_2)
            out_2 = res_2.text
            total_p_tok += p_tok_2
            total_c_tok += c_tok_2
            if out_2 and _output_rank(out_2, qc_flags_2) <= _output_rank(out_1, qc_flags_1):
                chosen_out = out_2
                chosen_restored_spans = res_2.restored_spans
                chosen_tps = tps_2
                chosen_flags = list(qc_flags_2)
            retry_sec = time.perf_counter() - retry_started

        postprocess_started = time.perf_counter()
        final_text, male_pronoun = postprocess_chunk_text(
            chosen_out,
            normalize_quotes=normalize_quotes,
            yuri_pronoun_alert=yuri_pronoun_alert,
            protected_spans=soft_spans,
            protected_intervals=chosen_restored_spans,
        )
        if male_pronoun:
            chosen_flags.append("male_pronoun_detected")
        postprocess_sec = time.perf_counter() - postprocess_started

        chunk_elapsed = max(1e-4, time.perf_counter() - t_chunk_start)
        flag_str = ",".join(chosen_flags) if chosen_flags else "none"
        self.logger.log(
            "INFER",
            f"chunk #{chunk.index + 1} | chars={len(chunk.text)} | "
            f"glossary_hits={len(plan.manual_entries)}+{len(plan.auto_entries)}auto | "
            f"policy={policy.value} | max_tok={max_tokens} | time={chunk_elapsed:.2f}s | "
            f"tok={total_p_tok}/{total_c_tok} ({chosen_tps:.1f} tok/s) | "
            f"retry={retried} | flags={flag_str}",
        )
        _log_phases(2 if retried else 1, postprocess_sec)
        return ChunkTranslationResult(
            index=chunk.index,
            src_chars=len(chunk.text),
            matched_terms=len(plan.effective_entries),
            text=final_text,
            trailing_sep=chunk.trailing_sep,
            elapsed_sec=chunk_elapsed,
            prompt_tokens=total_p_tok,
            completion_tokens=total_c_tok,
            tok_per_sec=chosen_tps,
            retried=retried,
            flags=chosen_flags,
            src_text=chunk.text,
            prev_jp_context=chunk.prev_jp_context,
        )

    async def retranslate_single_chunk(
        self,
        chunk_index: int,
        jp_text: str,
        trailing_sep: str = "\n",
        prev_jp_context: str = "",
        prev_zh_context: str = "",
        base_glossary: Sequence[GlossaryEntry] = (),
        extra_glossary_text: str = "",
        naming_policy: NamingPolicy | str = DEFAULT_NAMING_POLICY,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        normalize_quotes: bool = True,
        yuri_pronoun_alert: bool = True,
        allow_retry: bool = False,
        registry: Optional[DocumentNameRegistry] = None,
    ) -> ChunkTranslationResult:
        """Retranslate a single selected chunk with custom sampling parameters & supplementary glossary."""
        extra_entries = parse_glossary(extra_glossary_text, source="manual")
        merged_glossary = merge_glossaries(extra_entries, base_glossary)
        chunk = TextChunk(
            index=int(chunk_index),
            text=jp_text,
            trailing_sep=trailing_sep,
            prev_jp_context=prev_jp_context,
        )
        self.logger.log(
            "RETUNE",
            f"chunk #{chunk.index + 1} | chars={len(jp_text)} | "
            f"temp={temperature if temperature is not None else self.decode_cfg.temperature:.2f} | "
            f"freq_pen={frequency_penalty if frequency_penalty is not None else self.decode_cfg.frequency_penalty:.2f} | "
            f"extra_terms={len(extra_entries)}",
        )
        async with self._create_session_context() as session:
            return await self.translate_single_chunk(
                session=session,
                chunk=chunk,
                glossary=merged_glossary,
                prev_zh_context=prev_zh_context,
                naming_policy=naming_policy,
                normalize_quotes=normalize_quotes,
                yuri_pronoun_alert=yuri_pronoun_alert,
                temperature=temperature,
                top_p=top_p,
                frequency_penalty=frequency_penalty,
                allow_retry=allow_retry,
                registry=registry,
            )

    async def translate_document_stream_events(
        self,
        raw_jp_text: str,
        raw_glossary: str = "",
        glossary_entries: Optional[Sequence[GlossaryEntry]] = None,
        naming_policy: NamingPolicy | str = DEFAULT_NAMING_POLICY,
        mode: str = "parallel",
        chunk_max_chars: int = 500,
        normalize_quotes: bool = True,
        yuri_pronoun_alert: bool = True,
        heartbeat_interval_sec: float = 1.5,
        cancel_event: Optional[threading.Event] = None,
    ) -> AsyncGenerator[DocumentStreamEvent, None]:
        """Stream structured DocumentStreamEvent updates with 1.5s real-time heartbeat."""
        document_prep_started = time.perf_counter()
        policy = parse_naming_policy(naming_policy)
        chunks = split_japanese_text(raw_jp_text, target_max_chars=chunk_max_chars)
        total_chunks = len(chunks)
        total_jp_chars = sum(len(c.text) for c in chunks)
        if total_chunks == 0:
            yield DocumentStreamEvent(
                progress_banner="等待输入待翻译日文文本",
                assembled_text="",
                results=[],
                done=True,
            )
            return

        extra_parsed = parse_glossary(raw_glossary, source="manual")
        manual_glossary = (
            merge_glossaries(extra_parsed, glossary_entries)
            if glossary_entries
            else extra_parsed
        )
        registry_started = time.perf_counter()
        doc_registry = build_document_name_registry(
            raw_jp_text,
            manual_entries=manual_glossary,
            naming_policy=policy,
        )
        registry_sec = time.perf_counter() - registry_started
        # Resolver consumes document bare locks directly from the shared registry.
        glossary = manual_glossary
        glossary_total = len({entry.src for entry in glossary} | set(doc_registry.safe_bare_stems))
        concurrency = self.tier.parallel if mode == "parallel" else 1
        log_stage_timings(self.logger, {
            "preprocess": max(0.0, time.perf_counter() - document_prep_started - registry_sec),
            "registry": registry_sec,
        }, chunks=total_chunks, terms=glossary_total)

        baseline_pred_tok = 0
        if self.metrics_probe is not None:
            try:
                baseline_pred_tok, _, _, _ = self.metrics_probe()
            except Exception:
                baseline_pred_tok = 0

        self.logger.log(
            "TASK",
            f"START | total_chars={total_jp_chars} | chunks={total_chunks} | "
            f"mode={mode} | concurrency={concurrency} | policy={policy.value} | "
            f"glossary_total={glossary_total}",
        )
        t_start = time.perf_counter()
        results: List[Optional[ChunkTranslationResult]] = [None] * total_chunks
        done_count = 0

        def _assemble_partial(done_cnt: int, is_cancelled: bool = False) -> str:
            parts: List[str] = []
            for idx, res in enumerate(results):
                if res is not None:
                    parts.append(res.text)
                    parts.append(res.trailing_sep or ("\n" if idx < total_chunks - 1 else ""))
                elif not is_cancelled and done_cnt < total_chunks and mode == "parallel":
                    parts.append(f"[第 {idx + 1}/{total_chunks} 段并发推理中...]")
                    parts.append(
                        chunks[idx].trailing_sep or ("\n" if idx < total_chunks - 1 else "")
                    )
            return "".join(parts).strip("\n")

        backend_name = "Mock 引擎" if self.is_mock else "llama-server"
        yield DocumentStreamEvent(
            progress_banner=(
                f"⏳ 已切分 {total_chunks} 段（共 {total_jp_chars} 字），正在分发至 {backend_name}"
                f"（模式：{mode}，并发：{concurrency}，策略：{policy.value}）..."
            ),
            assembled_text=_assemble_partial(0),
            results=list(results),
            done=False,
        )

        event_queue: asyncio.Queue[Tuple[str, Any]] = asyncio.Queue()

        async def _producer() -> None:
            try:
                async with self._create_session_context() as session:
                    if mode == "serial":
                        prev_zh_tail = ""
                        for chunk in chunks:
                            if cancel_event is not None and cancel_event.is_set():
                                await event_queue.put(("cancelled", None))
                                return
                            res = await self.translate_single_chunk(
                                session=session,
                                chunk=chunk,
                                glossary=glossary,
                                prev_zh_context=prev_zh_tail,
                                naming_policy=policy,
                                normalize_quotes=normalize_quotes,
                                yuri_pronoun_alert=yuri_pronoun_alert,
                                registry=doc_registry,
                            )
                            prev_zh_tail = extract_tail_context(res.text, max_chars=150)
                            await event_queue.put(("chunk", res))
                    else:
                        sem = asyncio.Semaphore(concurrency)

                        async def _bounded_worker(c: TextChunk) -> Optional[ChunkTranslationResult]:
                            queued_at = time.perf_counter()
                            async with sem:
                                if cancel_event is not None and cancel_event.is_set():
                                    return None
                                queue_token = _QUEUE_WAIT_SECONDS.set(time.perf_counter() - queued_at)
                                try:
                                    return await self.translate_single_chunk(
                                        session=session,
                                        chunk=c,
                                        glossary=glossary,
                                        prev_zh_context="",
                                        naming_policy=policy,
                                        normalize_quotes=normalize_quotes,
                                        yuri_pronoun_alert=yuri_pronoun_alert,
                                        registry=doc_registry,
                                    )
                                finally:
                                    _QUEUE_WAIT_SECONDS.reset(queue_token)

                        tasks = [asyncio.create_task(_bounded_worker(c)) for c in chunks]
                        try:
                            for fut in asyncio.as_completed(tasks):
                                if cancel_event is not None and cancel_event.is_set():
                                    for pending in tasks:
                                        if not pending.done():
                                            pending.cancel()
                                    await asyncio.gather(*tasks, return_exceptions=True)
                                    await event_queue.put(("cancelled", None))
                                    return
                                res = await fut
                                if res is not None:
                                    await event_queue.put(("chunk", res))
                        except BaseException:
                            for pending in tasks:
                                if not pending.done():
                                    pending.cancel()
                            await asyncio.gather(*tasks, return_exceptions=True)
                            raise
                if cancel_event is not None and cancel_event.is_set():
                    await event_queue.put(("cancelled", None))
                else:
                    await event_queue.put(("done", None))
            except asyncio.CancelledError:
                await event_queue.put(("cancelled", None))
            except Exception as exc:
                await event_queue.put(("error", exc))

        producer_task = asyncio.create_task(_producer())
        hb_ticks = 0
        was_cancelled = False

        try:
            while True:
                if cancel_event is not None and cancel_event.is_set() and not producer_task.done():
                    producer_task.cancel()
                try:
                    kind, payload = await asyncio.wait_for(
                        event_queue.get(), timeout=max(0.15, float(heartbeat_interval_sec))
                    )
                except asyncio.TimeoutError:
                    hb_ticks += 1
                    elapsed_now = time.perf_counter() - t_start
                    metrics_badge = ""
                    if self.metrics_probe is not None:
                        try:
                            pred_tot, proc_slots, defer_cnt, srv_alive = self.metrics_probe()
                            delta_tok = max(0, pred_tot - baseline_pred_tok)
                            metrics_badge = (
                                f" | 活跃槽位 {proc_slots}/{self.tier.parallel} | 本次已生成 +{delta_tok} tok"
                            )
                            if hb_ticks % 4 == 0:
                                self.logger.log(
                                    "HEARTBEAT",
                                    f"waiting | done={done_count}/{total_chunks} | elapsed={elapsed_now:.1f}s | "
                                    f"active_slots={proc_slots} | queued={defer_cnt} | "
                                    f"delta_tokens=+{delta_tok} | server_alive={srv_alive}",
                                )
                        except Exception:
                            pass
                    yield DocumentStreamEvent(
                        progress_banner=(
                            f"⏳ 推理进行中：已完成 {done_count}/{total_chunks} 段 | "
                            f"已耗时 {elapsed_now:.1f}s{metrics_badge}"
                        ),
                        assembled_text=_assemble_partial(done_count),
                        results=list(results),
                        done=False,
                    )
                    continue

                if kind == "chunk":
                    res = payload
                    results[res.index] = res
                    done_count += 1
                    elapsed_now = time.perf_counter() - t_start
                    mode_desc = "串行精翻滑窗" if mode == "serial" else f"极速并发 x{concurrency}"
                    yield DocumentStreamEvent(
                        progress_banner=(
                            f"⚡ 正在翻译：已完成 {done_count}/{total_chunks} 段 | "
                            f"已耗时 {elapsed_now:.1f}s（{mode_desc}）"
                        ),
                        assembled_text=_assemble_partial(done_count),
                        results=list(results),
                        done=False,
                    )
                elif kind == "cancelled":
                    was_cancelled = True
                    break
                elif kind == "error":
                    raise payload
                elif kind == "done":
                    break
        finally:
            if not producer_task.done():
                producer_task.cancel()
            await asyncio.gather(producer_task, return_exceptions=True)

        total_elapsed = max(1e-4, time.perf_counter() - t_start)
        if was_cancelled:
            self.logger.log(
                "TASK",
                f"CANCELLED | completed_chunks={done_count}/{total_chunks} | elapsed={total_elapsed:.2f}s",
            )
            yield DocumentStreamEvent(
                progress_banner=(
                    f"⏹️ 已安全取消：保留已完成 {done_count}/{total_chunks} 段 | 已耗时 {total_elapsed:.2f}s"
                ),
                assembled_text=_assemble_partial(done_count, is_cancelled=True),
                results=list(results),
                done=True,
                cancelled=True,
            )
            return

        chars_per_sec = total_jp_chars / total_elapsed
        all_flags: List[str] = []
        retries_cnt = 0
        for r in results:
            if r is not None:
                if r.retried:
                    retries_cnt += 1
                all_flags.extend(r.flags)

        flag_counter = collections.Counter(all_flags)
        flag_summary = (
            ",".join(f"{k}:{v}" for k, v in sorted(flag_counter.items()))
            if flag_counter
            else "clean"
        )
        self.logger.log(
            "TASK",
            f"DONE | total_chars={total_jp_chars} | chunks={total_chunks} | mode={mode} | "
            f"policy={policy.value} | elapsed={total_elapsed:.2f}s | speed={chars_per_sec:.1f} chars/s | "
            f"retries={retries_cnt} | alerts={flag_summary}",
        )
        alert_badge = f" | 告警：{flag_summary}" if flag_counter else " | 质检全部通过"
        yield DocumentStreamEvent(
            progress_banner=(
                f"✅ 已完成 {total_chunks}/{total_chunks} 段 | 总耗时 {total_elapsed:.2f}s "
                f"（{chars_per_sec:.0f} 日文字/秒）{alert_badge}"
            ),
            assembled_text=_assemble_partial(total_chunks),
            results=list(results),
            done=True,
            cancelled=False,
        )

    async def translate_document_stream(
        self,
        raw_jp_text: str,
        raw_glossary: str = "",
        glossary_entries: Optional[Sequence[GlossaryEntry]] = None,
        naming_policy: NamingPolicy | str = DEFAULT_NAMING_POLICY,
        mode: str = "parallel",
        chunk_max_chars: int = 500,
        normalize_quotes: bool = True,
        yuri_pronoun_alert: bool = True,
        heartbeat_interval_sec: float = 1.5,
        cancel_event: Optional[threading.Event] = None,
    ) -> AsyncGenerator[Tuple[str, str], None]:
        """Backward-compatible `(progress_banner, assembled_text)` async generator."""
        async for ev in self.translate_document_stream_events(
            raw_jp_text=raw_jp_text,
            raw_glossary=raw_glossary,
            glossary_entries=glossary_entries,
            naming_policy=naming_policy,
            mode=mode,
            chunk_max_chars=chunk_max_chars,
            normalize_quotes=normalize_quotes,
            yuri_pronoun_alert=yuri_pronoun_alert,
            heartbeat_interval_sec=heartbeat_interval_sec,
            cancel_event=cancel_event,
        ):
            yield ev.progress_banner, ev.assembled_text


class _NullAsyncContext:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


class _SSEReadTimeoutError(Exception):
    """Raised when SSE stream stalls between events longer than `token_read_timeout_sec`."""


class LlamaServerClient(BaseInferenceClient):
    """Real SSE streaming HTTP client talking to local `llama-server` on Colab GPU."""

    is_mock: bool = False

    def __init__(
        self,
        base_url: str,
        tier: ModelTierSpec,
        logger: StructuredLogger,
        decode_cfg: DecodeConfig = DECODE_BASELINE,
        metrics_probe: Optional[Callable[[], Tuple[int, int, int, bool]]] = None,
        token_read_timeout_sec: float = 60.0,
        chunk_total_timeout_sec: float = 180.0,
        http_transport: Optional[Any] = None,
        http_client_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        super().__init__(
            tier=tier,
            logger=logger,
            decode_cfg=decode_cfg,
            metrics_probe=metrics_probe,
        )
        self.base_url = base_url.rstrip("/")
        self.token_read_timeout_sec = float(token_read_timeout_sec)
        self.chunk_total_timeout_sec = float(chunk_total_timeout_sec)
        self._http_transport = http_transport
        self._http_client_factory = http_client_factory

    def _create_session_context(self) -> Any:
        if self._http_client_factory is not None:
            return self._http_client_factory()
        import httpx

        kwargs: Dict[str, Any] = {}
        if self._http_transport is not None:
            kwargs["transport"] = self._http_transport
        return httpx.AsyncClient(**kwargs)

    async def _call_chat_completion(
        self,
        http_client: Any,
        messages: List[Dict[str, str]],
        temperature: float,
        top_p: float,
        frequency_penalty: float,
        max_tokens: int,
        token_read_timeout_sec: Optional[float] = None,
        chunk_total_timeout_sec: Optional[float] = None,
    ) -> Tuple[str, int, int, float]:
        read_to = (
            self.token_read_timeout_sec
            if token_read_timeout_sec is None
            else float(token_read_timeout_sec)
        )
        total_to = (
            self.chunk_total_timeout_sec
            if chunk_total_timeout_sec is None
            else float(chunk_total_timeout_sec)
        )

        payload = {
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "frequency_penalty": frequency_penalty,
            "max_tokens": max_tokens,
            "stop": list(self.decode_cfg.stop_sequences),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        try:
            import httpx

            stream_timeout: Any = httpx.Timeout(
                connect=10.0,
                read=read_to,
                write=15.0,
                pool=15.0,
            )
        except ImportError:
            stream_timeout = read_to

        t0 = time.perf_counter()
        content_parts: List[str] = []
        usage: Dict[str, Any] = {}
        timings: Dict[str, Any] = {}
        sse_pieces = 0
        status_code: Any = "N/A"

        async def _consume_sse() -> None:
            nonlocal usage, timings, sse_pieces, status_code
            async with http_client.stream(
                "POST",
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                timeout=stream_timeout,
            ) as resp:
                status_code = resp.status_code
                resp.raise_for_status()
                line_iter = resp.aiter_lines().__aiter__()
                while True:
                    try:
                        raw_line = await asyncio.wait_for(
                            line_iter.__anext__(), timeout=read_to
                        )
                    except StopAsyncIteration:
                        break
                    except asyncio.TimeoutError:
                        raise _SSEReadTimeoutError(
                            f"token 间隔读超时 (read>{read_to:.1f}s)"
                        ) from None

                    line = raw_line.strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        pkt = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    if isinstance(pkt.get("usage"), dict):
                        usage = pkt["usage"]
                    if isinstance(pkt.get("timings"), dict):
                        timings = pkt["timings"]

                    choices = pkt.get("choices") or []
                    if choices:
                        c0 = choices[0] or {}
                        delta = c0.get("delta") or c0.get("message") or {}
                        piece = delta.get("content") or ""
                        if piece:
                            content_parts.append(piece)
                            sse_pieces += 1
                            self.last_inference_mono = time.monotonic()

        self._mark_request_start()
        try:
            await asyncio.wait_for(_consume_sse(), timeout=total_to)
        except _SSEReadTimeoutError as read_exc:
            elapsed_err = time.perf_counter() - t0
            raise RuntimeError(
                f"llama-server 流式分片读超时 ({read_exc}, "
                f"HTTP={status_code}, recv_chunks={sse_pieces}, elapsed={elapsed_err:.1f}s)"
            ) from None
        except asyncio.TimeoutError:
            elapsed_err = time.perf_counter() - t0
            raise RuntimeError(
                f"llama-server 单段流式推理总耗时超限 (TimeoutError>{total_to:.1f}s, "
                f"HTTP={status_code}, recv_chunks={sse_pieces}, elapsed={elapsed_err:.1f}s)"
            ) from None
        except Exception as exc:
            elapsed_err = time.perf_counter() - t0
            err_status = getattr(getattr(exc, "response", None), "status_code", status_code)
            raise RuntimeError(
                f"llama-server 流式 API 调用异常 ({exc.__class__.__name__}, "
                f"HTTP={err_status}, recv_chunks={sse_pieces}, elapsed={elapsed_err:.1f}s)"
            ) from None
        finally:
            self._mark_request_end()

        elapsed = max(1e-4, time.perf_counter() - t0)
        raw_text = "".join(content_parts)
        prompt_tokens = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
        completion_tokens = int(
            usage.get("completion_tokens") or timings.get("predicted_n") or sse_pieces
        )
        tok_per_sec = float(
            timings.get("predicted_per_second")
            or (completion_tokens / elapsed if completion_tokens > 0 else 0.0)
        )
        return sanitize_model_output(raw_text), prompt_tokens, completion_tokens, tok_per_sec

    async def _raw_chat_completion(
        self,
        session: Any,
        messages: List[Dict[str, str]],
        temperature: float,
        top_p: float,
        frequency_penalty: float,
        max_tokens: int,
    ) -> Tuple[str, int, int, float]:
        if session is None:
            async with self._create_session_context() as temp_client:
                return await self._call_chat_completion(
                    http_client=temp_client,
                    messages=messages,
                    temperature=temperature,
                    top_p=top_p,
                    frequency_penalty=frequency_penalty,
                    max_tokens=max_tokens,
                )
        return await self._call_chat_completion(
            http_client=session,
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            frequency_penalty=frequency_penalty,
            max_tokens=max_tokens,
        )


class MockInferenceClient(BaseInferenceClient):
    """Offline deterministic inference client for local UI debugging and automated unit tests."""

    is_mock: bool = True

    _COMMON_JP_PHRASE_MAP: Tuple[Tuple[str, str], ...] = (
        ("おはようございます", "早上好"),
        ("おはよう", "早安"),
        ("こんにちは", "你好"),
        ("こんばんは", "晚上好"),
        ("ありがとうございます", "非常感谢"),
        ("ありがとう", "谢谢"),
        ("ごめんなさい", "对不起"),
        ("すみません", "不好意思"),
        ("お姉さま", "姐姐大人"),
        ("お兄様", "哥哥大人"),
        ("先輩", "前辈"),
        ("せんぱい", "前辈"),
        ("先生", "老师"),
        ("ちゃん", "酱"),
        ("さん", "小姐"),
        ("くん", "君"),
        ("さま", "大人"),
        ("様", "大人"),
        ("私", "我"),
        ("彼女", "她"),
        ("好き", "喜欢"),
        ("本当", "真的"),
        ("今日", "今天"),
        ("明日", "明天"),
        ("一緒", "一起"),
    )

    def __init__(
        self,
        tier: ModelTierSpec,
        logger: StructuredLogger,
        decode_cfg: DecodeConfig = DECODE_BASELINE,
        simulated_latency_sec: float = 0.01,
        custom_responder: Optional[
            Callable[[List[Dict[str, str]], float, float], str]
        ] = None,
    ) -> None:
        super().__init__(
            tier=tier,
            logger=logger,
            decode_cfg=decode_cfg,
            metrics_probe=self._mock_metrics_probe,
        )
        self.simulated_latency_sec = max(0.0, float(simulated_latency_sec))
        self.custom_responder = custom_responder
        self.total_predicted_tokens: int = 0
        self.call_records: List[Dict[str, Any]] = []

    def _mock_metrics_probe(self) -> Tuple[int, int, int, bool]:
        return self.total_predicted_tokens, self.active_requests, 0, True

    @staticmethod
    def _extract_source_and_glossary_from_messages(
        messages: Sequence[Dict[str, str]],
    ) -> Tuple[str, List[Tuple[str, str]]]:
        user_msg = messages[-1]["content"] if messages else ""
        pairs: List[Tuple[str, str]] = []

        # Extract Glossary mappings from Murasaki / Sakura / HY-MT prompt layouts
        for line in user_msg.splitlines():
            s = line.strip()
            if "=>" in s and not s.startswith("【"):
                left, right = s.split("=>", 1)
                dst = re.sub(r"（.*?）$", "", right.strip()).strip()
                pairs.append((left.strip(), dst))
            elif "->" in s and not s.startswith("["):
                left, right = s.split("->", 1)
                dst = right.split("#", 1)[0].strip()
                pairs.append((left.strip(), dst))
            elif " 翻译成" in s:
                left, right = s.split(" 翻译成", 1)
                if len(left.strip()) <= 24:
                    pairs.append((left.strip(), right.strip()))

        # Extract target Japanese chunk text
        if "【待翻译日文】\n" in user_msg:
            jp_chunk = user_msg.split("【待翻译日文】\n", 1)[1]
        elif "将下面的日文文本根据对应关系和备注翻译成中文：\n" in user_msg:
            jp_chunk = user_msg.split("将下面的日文文本根据对应关系和备注翻译成中文：\n", 1)[1]
        elif "把下面的日文文本翻译成中文：\n" in user_msg:
            jp_chunk = user_msg.split("把下面的日文文本翻译成中文：\n", 1)[1]
        elif "将下面的日文文本翻译成中文：\n" in user_msg:
            jp_chunk = user_msg.split("将下面的日文文本翻译成中文：\n", 1)[1]
        elif "不要额外解释：\n" in user_msg:
            jp_chunk = user_msg.split("不要额外解释：\n", 1)[1]
        else:
            jp_chunk = user_msg

        pairs.sort(key=lambda item: (-len(item[0]), item[0]))
        return jp_chunk, pairs

    def _deterministic_translate(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        frequency_penalty: float,
    ) -> str:
        if self.custom_responder is not None:
            return self.custom_responder(messages, temperature, frequency_penalty)

        jp_chunk, glossary_pairs = self._extract_source_and_glossary_from_messages(messages)
        # Protect glossary/locked targets with placeholders first so kana scrubbing never touches them
        placeholders: Dict[str, str] = {}
        working = jp_chunk
        for idx, (src, dst) in enumerate(glossary_pairs):
            if src and src in working:
                ph = f"__GLOSS_{idx}__"
                placeholders[ph] = dst
                working = working.replace(src, ph)

        for jp_word, zh_word in self._COMMON_JP_PHRASE_MAP:
            if jp_word in working:
                working = working.replace(jp_word, zh_word)

        # Replace remaining Hiragana/Katakana runs with natural Chinese filler to pass QC cleanly
        working = re.sub(r"[\u3040-\u309F\u30A1-\u30FA\u30FD-\u30FFー]+", "轻声说道", working)

        for ph, dst in placeholders.items():
            working = working.replace(ph, dst)

        return working

    async def _raw_chat_completion(
        self,
        session: Any,
        messages: List[Dict[str, str]],
        temperature: float,
        top_p: float,
        frequency_penalty: float,
        max_tokens: int,
    ) -> Tuple[str, int, int, float]:
        self._mark_request_start()
        t0 = time.perf_counter()
        try:
            if self.simulated_latency_sec > 0:
                await asyncio.sleep(self.simulated_latency_sec)
            out_text = self._deterministic_translate(messages, temperature, frequency_penalty)
            sanitized = sanitize_model_output(out_text)
            p_tok = max(8, sum(len(m.get("content", "")) for m in messages) // 2)
            c_tok = max(4, len(sanitized))
            self.total_predicted_tokens += c_tok
            self.call_records.append(
                {
                    "messages": messages,
                    "temperature": temperature,
                    "top_p": top_p,
                    "frequency_penalty": frequency_penalty,
                    "max_tokens": max_tokens,
                }
            )
        finally:
            self._mark_request_end()

        elapsed = max(1e-4, time.perf_counter() - t0)
        return sanitized, p_tok, c_tok, c_tok / elapsed
