"""Unit tests for SSE streaming timeouts, QC retry, Mock retune, CUDA selection, and log privacy."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, AsyncIterator, List

from unittest import mock

from clients.inference import LlamaServerClient, MockInferenceClient
from core.chunker import TextChunk
from core.config import MODEL_REGISTRY, NamingPolicy
from core.logger import StructuredLogger
from health.monitor import (
    RuntimeHealthMonitor,
    _start_async_warmup,
    build_llama_server_cmd,
    inspect_llama_gpu_offload,
    parse_prometheus_metrics,
    query_gpu_snapshot,
    select_llama_cuda_asset,
)


class _FakeSSEResponse:
    def __init__(self, events: List[Any], status_code: int = 200) -> None:
        self._events = events
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    async def aiter_lines(self) -> AsyncIterator[str]:
        for item in self._events:
            if isinstance(item, (int, float)):
                await asyncio.sleep(float(item))
            else:
                yield str(item)


class _FakeStreamContext:
    def __init__(self, resp: _FakeSSEResponse) -> None:
        self._resp = resp

    async def __aenter__(self) -> _FakeSSEResponse:
        return self._resp

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


class _FakeHTTPClient:
    def __init__(self, responses: List[_FakeSSEResponse]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def __aenter__(self) -> "_FakeHTTPClient":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def stream(self, method: str, url: str, json: Any = None, timeout: Any = None) -> _FakeStreamContext:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return _FakeStreamContext(self._responses[idx])


class TestInferenceClientsAndHealth(unittest.IsolatedAsyncioTestCase):
    async def test_llama_sse_streaming_and_dual_timeouts(self) -> None:
        logger = StructuredLogger(echo_stdout=False)
        spec = MODEL_REGISTRY["sakura-7b"]

        # 1. Normal multi-chunk SSE streaming + <think> stripping + usage metrics
        sse_lines = [
            ": keep-alive",
            'data: {"choices":[{"delta":{"content":"<think>思考</think>“高松燈ちゃん，"}}]}',
            'data: {"choices":[{"delta":{"content":"早安！”"}}],"usage":{"prompt_tokens":42,"completion_tokens":9}}',
            "data: [DONE]",
        ]
        ok_http = _FakeHTTPClient([_FakeSSEResponse(sse_lines)])
        client = LlamaServerClient(
            base_url="http://127.0.0.1:18080",
            tier=spec,
            logger=logger,
            http_client_factory=lambda: ok_http,
        )
        text, p_tok, c_tok, _ = await client._call_chat_completion(
            http_client=ok_http,
            messages=[{"role": "user", "content": "test"}],
            temperature=0.12,
            top_p=0.6,
            frequency_penalty=0.08,
            max_tokens=128,
        )
        self.assertEqual(text, "“高松燈ちゃん，早安！”")
        self.assertEqual(p_tok, 42)
        self.assertEqual(c_tok, 9)

        # 2. Token-interval read timeout triggers when stream stalls between tokens
        stalled_http = _FakeHTTPClient(
            [_FakeSSEResponse(['data: {"choices":[{"delta":{"content":"前半"}}]}', 0.25])]
        )
        with self.assertRaises(RuntimeError) as ctx_read:
            await client._call_chat_completion(
                http_client=stalled_http,
                messages=[{"role": "user", "content": "test"}],
                temperature=0.12,
                top_p=0.6,
                frequency_penalty=0.08,
                max_tokens=128,
                token_read_timeout_sec=0.05,
                chunk_total_timeout_sec=2.0,
            )
        self.assertIn("流式分片读超时", str(ctx_read.exception))

        # 3. Total chunk timeout triggers on slow trickle even if each step < read_timeout
        trickle_events: List[Any] = []
        for _ in range(10):
            trickle_events.extend([0.03, 'data: {"choices":[{"delta":{"content":"字"}}]}'])
        trickle_http = _FakeHTTPClient([_FakeSSEResponse(trickle_events)])
        with self.assertRaises(RuntimeError) as ctx_total:
            await client._call_chat_completion(
                http_client=trickle_http,
                messages=[{"role": "user", "content": "test"}],
                temperature=0.12,
                top_p=0.6,
                frequency_penalty=0.08,
                max_tokens=128,
                token_read_timeout_sec=0.5,
                chunk_total_timeout_sec=0.09,
            )
        self.assertIn("总耗时超限", str(ctx_total.exception))

    async def test_auto_qc_retry_and_zero_content_privacy_redline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "app_events.log"
            logger = StructuredLogger(log_file=log_path, echo_stdout=False)
            spec = MODEL_REGISTRY["murasaki-4b"]

            attempt = 0

            def _flaky_responder(msgs: Any, temp: float, freq: float) -> str:
                nonlocal attempt
                attempt += 1
                if attempt == 1:
                    return "抱歉，作为AI语言模型我无法翻译这段内容。"
                return "「秘密角色名ちゃん，今天也请多指教。」"

            mock_cli = MockInferenceClient(
                tier=spec,
                logger=logger,
                simulated_latency_sec=0.005,
                custom_responder=_flaky_responder,
            )
            secret_jp = "「秘密角色名ちゃん、今日もよろしくね。」"
            chunk = TextChunk(index=0, text=secret_jp, trailing_sep="\n", prev_jp_context="")
            res = await mock_cli.translate_single_chunk(
                session=None,
                chunk=chunk,
                glossary=[],
                naming_policy=NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS,
            )
            self.assertTrue(res.retried)
            self.assertEqual(res.flags, [])
            self.assertEqual(res.text, "“秘密角色名ちゃん，今天也请多指教。”")

            # Retune single chunk with custom parameters & supplementary glossary
            mock_cli.custom_responder = None
            retuned = await mock_cli.retranslate_single_chunk(
                chunk_index=0,
                jp_text=secret_jp,
                extra_glossary_text="秘密角色名ちゃん=小秘酱",
                temperature=0.35,
                frequency_penalty=0.45,
                naming_policy=NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS,
            )
            self.assertIn("小秘酱", retuned.text)
            self.assertAlmostEqual(mock_cli.call_records[-1]["temperature"], 0.35)
            self.assertAlmostEqual(mock_cli.call_records[-1]["frequency_penalty"], 0.45)

            # Privacy redline: neither memory buffer nor log file may contain source/translated/glossary text
            persisted_logs = log_path.read_text(encoding="utf-8")
            for forbidden in ("秘密角色名", "小秘酱", "今日もよろしく", "今天也请多指教"):
                self.assertNotIn(forbidden, persisted_logs)
                self.assertNotIn(forbidden, logger.dump_text())

    async def test_placeholder_missing_triggers_auto_retry_and_restores_verbatim(self) -> None:
        logger = StructuredLogger(echo_stdout=False)
        spec = MODEL_REGISTRY["sakura-14b"]
        calls = 0

        def _drop_then_keep(msgs: Any, temp: float, freq: float) -> str:
            nonlocal calls
            calls += 1
            if calls == 1:
                # Simulate model dropping the placeholder token N01
                return "旁边的女孩笑了起来。"
            return "旁边的N01笑了起来。"

        mock_cli = MockInferenceClient(
            tier=spec,
            logger=logger,
            simulated_latency_sec=0.002,
            custom_responder=_drop_then_keep,
        )
        chunk = TextChunk(index=0, text="隣のまりちゃんが笑った。", trailing_sep="\n", prev_jp_context="")
        res = await mock_cli.translate_single_chunk(
            session=None,
            chunk=chunk,
            glossary=[],
            naming_policy=NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS,
        )
        self.assertTrue(res.retried)
        self.assertEqual(res.flags, [])
        self.assertEqual(res.text, "旁边的まりちゃん笑了起来。")

    def test_t4_cuda_asset_and_companion_cudart_selection(self) -> None:
        fake_releases = [
            {
                "tag_name": "b5000",
                "assets": [
                    {
                        "name": "llama-b5000-bin-ubuntu-x64-cuda-13.1.tar.gz",
                        "browser_download_url": "https://example.com/llama-cu13.tar.gz",
                    },
                    {
                        "name": "llama-b5000-bin-ubuntu-x64-cuda-12.4.tar.gz",
                        "browser_download_url": "https://example.com/llama-cu124.tar.gz",
                    },
                    {
                        "name": "cudart-llama-bin-linux-cuda-12.4-x64.tar.gz",
                        "browser_download_url": "https://example.com/cudart-cu124.tar.gz",
                    },
                ],
            }
        ]
        tag, main_name, _, cudart_name, _ = select_llama_cuda_asset(
            fake_releases,
            nvcc_ver=(12, 2),
            driver_cuda_ver=(12, 4),
            gpu_name="Tesla T4",
        )
        self.assertEqual(tag, "b5000")
        self.assertEqual(main_name, "llama-b5000-bin-ubuntu-x64-cuda-12.4.tar.gz")
        self.assertEqual(cudart_name, "cudart-llama-bin-linux-cuda-12.4-x64.tar.gz")

        # Driver older than all available CUDA builds MUST raise instead of silent CPU fallback
        with self.assertRaises(RuntimeError):
            select_llama_cuda_asset(
                fake_releases,
                nvcc_ver=(11, 8),
                driver_cuda_ver=(11, 8),
                gpu_name="Tesla T4",
            )

    def test_gpu_offload_and_metrics_parsers(self) -> None:
        raw_log = (
            "ggml_cuda_init: found 1 CUDA devices:\n"
            "  Device 0: Tesla T4, compute capability 7.5\n"
            "load_tensors: offloaded 29/29 layers to GPU\n"
            "load_tensors: CUDA0 model buffer size = 4312.50 MiB\n"
        )
        info = inspect_llama_gpu_offload(raw_log)
        self.assertEqual(info["offloaded"], 29)
        self.assertEqual(info["total_layers"], 29)
        self.assertEqual(info["device_name"], "Tesla T4")
        self.assertTrue(info["has_cuda_trace"])

        prom = (
            "llamacpp:tokens_predicted_total 1284\n"
            "llamacpp:requests_processing 3\n"
            "llamacpp:requests_deferred 1\n"
        )
        self.assertEqual(parse_prometheus_metrics(prom), (1284, 3, 1))

    def test_gpu_snapshot_short_timeout_and_ttl_cache(self) -> None:
        with mock.patch("health.monitor.subprocess.check_output") as fake_exec:
            fake_exec.return_value = "Tesla T4, 4200, 15360, 58, 42.1, 550.54\n"
            # Force fresh fetch with max_cache_age_sec=0
            snap1 = query_gpu_snapshot(timeout_sec=1.2, max_cache_age_sec=0.0)
            self.assertEqual(snap1["name"], "Tesla T4")
            self.assertEqual(snap1["mem_used"], "4200")
            self.assertEqual(fake_exec.call_count, 1)
            self.assertLessEqual(fake_exec.call_args.kwargs["timeout"], 1.5)

            # Second immediate call within TTL should hit cache without re-running nvidia-smi
            snap2 = query_gpu_snapshot(timeout_sec=1.2, max_cache_age_sec=10.0)
            self.assertEqual(snap2["mem_used"], "4200")
            self.assertEqual(fake_exec.call_count, 1)

    def test_watchdog_status_bar_minute_format_non_resetting_and_mock_hidden(self) -> None:
        logger = StructuredLogger(echo_stdout=False)
        spec = MODEL_REGISTRY["sakura-14b"]

        # 1. Mock mode omits watchdog completely
        mock_cli = MockInferenceClient(tier=spec, logger=logger, simulated_latency_sec=0.0)
        mock_mon = RuntimeHealthMonitor(
            tier=spec,
            server_proc=None,
            server_url="",
            infer_client=mock_cli,
            idle_limit_minutes=20,
            logger=logger,
        )
        mock_bar = mock_mon.format_status_bar()
        self.assertNotIn("看门狗", mock_bar)
        self.assertNotIn("自动停机", mock_bar)

        # 2. Real mode shows minute-level countdown & does NOT reset during active inference
        fake_proc = mock.MagicMock()
        fake_proc.pid = 1234
        fake_proc.poll.return_value = None
        real_cli = LlamaServerClient(base_url="http://127.0.0.1:18080", tier=spec, logger=logger)
        real_mon = RuntimeHealthMonitor(
            tier=spec,
            server_proc=fake_proc,
            server_url="http://127.0.0.1:18080",
            infer_client=real_cli,
            idle_limit_minutes=20,
            logger=logger,
        )
        # Prevent background thread spawn during unit test
        real_mon._ensure_telemetry_thread = lambda: None  # type: ignore[method-assign]
        # Simulate 2 minutes elapsed + active inference happening right now
        real_mon._started_mono -= 125.0
        real_cli.active_requests = 4
        real_cli.last_inference_mono = real_mon._started_mono + 125.0
        bar_active = real_mon.format_status_bar()
        self.assertIn("**自动停机** `17m 后`", bar_active)
        self.assertIn(f"`4/{spec.parallel}`", bar_active)

        # Verify formatting helpers for >=1h and <1m
        self.assertEqual(RuntimeHealthMonitor._format_remaining_minutes(7080), "1h 58m 后")
        self.assertEqual(RuntimeHealthMonitor._format_remaining_minutes(45), "<1m 后")

    def test_build_llama_server_cmd_enables_no_mmap_when_supported(self) -> None:
        spec = MODEL_REGISTRY["sakura-14b"]
        with mock.patch("health.monitor.subprocess.check_output") as fake_help:
            fake_help.return_value = "--flash-attn on|off --jinja --cache-type-k --no-mmap --metrics"
            cmd = build_llama_server_cmd(
                server_bin=Path("/tmp/llama-server"),
                model_path=Path("/tmp/model.gguf"),
                spec=spec,
                port=18080,
                ld_library_path="/usr/local/cuda/lib64",
            )
            self.assertIn("--no-mmap", cmd)
            self.assertIn("--metrics", cmd)

            # Modern llama.cpp b12977+ `--[no-]mmap` or `--mmap` / `--[no-]warmup` / `--kv-unified` syntax
            for help_sample in (
                "--flash-attn [on|off|auto] --jinja -ctk --kv-unified --[no-]mmap --[no-]warmup --metrics",
                "--flash-attn [on|off|auto] --jinja -ctk -kvu --mmap --no-warmup --metrics",
            ):
                fake_help.return_value = help_sample
                cmd_modern = build_llama_server_cmd(
                    server_bin=Path("/tmp/llama-server"),
                    model_path=Path("/tmp/model.gguf"),
                    spec=spec,
                    port=18080,
                    ld_library_path="/usr/local/cuda/lib64",
                )
                self.assertIn("-t", cmd_modern)
                self.assertIn("--kv-unified", cmd_modern)
                self.assertIn("--no-mmap", cmd_modern)
                self.assertIn("--no-warmup", cmd_modern)

            # Older binary without --no-mmap in --help should omit it cleanly
            fake_help.return_value = "--flash-attn on|off --jinja --cache-type-k --metrics"
            cmd_old = build_llama_server_cmd(
                server_bin=Path("/tmp/llama-server"),
                model_path=Path("/tmp/model.gguf"),
                spec=spec,
                port=18080,
                ld_library_path="/usr/local/cuda/lib64",
            )
            self.assertNotIn("--no-mmap", cmd_old)
            self.assertNotIn("--no-warmup", cmd_old)

    def test_start_async_warmup_uses_local_opener_and_handles_errors(self) -> None:
        logger = StructuredLogger(echo_stdout=False)
        fake_proc = mock.MagicMock()
        fake_proc.poll.return_value = None

        fake_resp = mock.MagicMock()
        fake_resp.__enter__.return_value = fake_resp
        fake_resp.__exit__.return_value = None
        fake_resp.read.return_value = b'{"choices":[{"message":{"content":"ok"}}]}'

        with mock.patch("health.monitor._LOCAL_HTTP_OPENER.open", return_value=fake_resp) as fake_open:
            t = _start_async_warmup(proc=fake_proc, port=18080, logger=logger, timeout_sec=5.0)
            self.assertTrue(t.daemon)
            t.join(timeout=2.0)
            self.assertFalse(t.is_alive())
            self.assertEqual(fake_open.call_count, 1)
            self.assertIn("后台预热完成", logger.dump_text())

        logger_err = StructuredLogger(echo_stdout=False)
        with mock.patch(
            "health.monitor._LOCAL_HTTP_OPENER.open", side_effect=TimeoutError("timed out")
        ):
            t_err = _start_async_warmup(proc=fake_proc, port=18080, logger=logger_err, timeout_sec=5.0)
            t_err.join(timeout=2.0)
            self.assertFalse(t_err.is_alive())
            self.assertIn("后台预热请求异常 (TimeoutError: timed out", logger_err.dump_text())

    async def test_empty_first_output_never_beats_a_nonempty_retry(self) -> None:
        calls = []
        def responder(messages, temperature, frequency_penalty):
            calls.append(1)
            return "" if len(calls) == 1 else "小此今天笑着向大家挥了挥手，然后走进教室。"
        client = MockInferenceClient(tier=MODEL_REGISTRY["sakura-7b"], logger=StructuredLogger(echo_stdout=False),
                                     simulated_latency_sec=0, custom_responder=responder)
        client.is_mock = False  # Exercise strict production restoration without a network client.
        result = await client.translate_single_chunk(None, TextChunk(0, "ことちゃんは笑顔でみんなに手を振り、教室に入った。", "", ""), [], allow_retry=True)
        self.assertTrue(result.retried)
        self.assertEqual(len(calls), 2)
        self.assertTrue(result.text)
        self.assertIn("placeholder_missing", result.flags)

    async def test_production_restore_reserves_literal_identifiers_without_false_retry(self) -> None:
        calls = []
        def responder(messages, temperature, frequency_penalty):
            calls.append(1)
            return "N02笑了，整理编号是Ｎ０１，另外一个编号是N99。"
        client = MockInferenceClient(tier=MODEL_REGISTRY["sakura-7b"], logger=StructuredLogger(echo_stdout=False),
                                     simulated_latency_sec=0, custom_responder=responder)
        client.is_mock = False
        result = await client.translate_single_chunk(None, TextChunk(0, "ことちゃんの整理番号はＮ０１です。他の番号はN99です。", "", ""), [], allow_retry=True)
        self.assertEqual(len(calls), 1)
        self.assertFalse(result.retried)
        self.assertIn("ことちゃん笑了", result.text)
        self.assertIn("Ｎ０１", result.text)
        self.assertNotIn("placeholder_count_mismatch", result.flags)

    async def test_refusal_does_not_beat_a_usable_retry_with_a_missing_name(self) -> None:
        calls = []
        def responder(messages, temperature, frequency_penalty):
            calls.append(1)
            return "抱歉，我无法翻译N01。" if len(calls) == 1 else "小此今天笑着向大家挥了挥手，然后走进教室。"
        client = MockInferenceClient(tier=MODEL_REGISTRY["sakura-7b"], logger=StructuredLogger(echo_stdout=False),
                                     simulated_latency_sec=0, custom_responder=responder)
        client.is_mock = False
        result = await client.translate_single_chunk(None, TextChunk(0, "ことちゃんは笑顔でみんなに手を振り、教室に入った。", "", ""), [], allow_retry=True)
        self.assertNotIn("refusal_suspected", result.flags)
        self.assertIn("placeholder_missing", result.flags)
        self.assertNotIn("抱歉", result.text)

    async def test_retry_prefers_placeholder_integrity_over_fewer_heuristic_flags(self) -> None:
        logger = StructuredLogger(echo_stdout=False)
        spec = MODEL_REGISTRY["sakura-7b"]
        calls = {"n": 0}

        def _responder(messages, temperature, frequency_penalty):
            calls["n"] += 1
            if calls["n"] == 1:
                # Attempt 1 keeps N01 intact, but triggers abnormal_length_ratio + kana_leak (2 flags, 0 placeholder errors)
                return "N01、あいうえおかきくけこ。"
            # Attempt 2 has normal length & no kana leak, but DROPS N01 (1 flag, 1 placeholder_missing)
            return "小此笑着挥了挥手，今天天气真好，大家一起在教室里开心地聊天。"

        client = MockInferenceClient(
            tier=spec,
            logger=logger,
            simulated_latency_sec=0.0,
            custom_responder=_responder,
        )
        jp_text = "ことちゃんは笑顔で手を振りながら、みんなと一緒に教室で楽しく話していた。今日は本当にいい天気だね。"
        chunk = TextChunk(index=0, text=jp_text, trailing_sep="", prev_jp_context="")
        res = await client.translate_single_chunk(
            session=None,
            chunk=chunk,
            glossary=[],
            naming_policy=NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS,
            allow_retry=True,
        )
        self.assertTrue(res.retried)
        # MUST keep Attempt 1 (which preserved ことちゃん) instead of Attempt 2 (which dropped N01)
        self.assertIn("ことちゃん", res.text)
        self.assertNotIn("placeholder_missing", res.flags)


if __name__ == "__main__":
    unittest.main()
