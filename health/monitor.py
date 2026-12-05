"""Cold-start CUDA binary/model bootstrapper, GPU layer verifier, and 2h idle unassign watchdog."""

from __future__ import annotations

import concurrent.futures
import importlib.util
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from clients.inference import BaseInferenceClient, LlamaServerClient, MockInferenceClient
from core.config import (
    APP_EVENT_LOG_PATH,
    BIN_CACHE_DIR,
    LLAMA_PID_FILE,
    LLAMA_RAW_LOG_PATH,
    MODEL_CACHE_DIR,
    MODEL_REGISTRY,
    RUNTIME_DIR,
    ModelTierSpec,
    resolve_runtime_dir,
)
from core.logger import StructuredLogger


METRICS_PREDICTED_RE = re.compile(
    r"^(?:llamacpp[:_])?tokens_predicted_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)",
    re.MULTILINE,
)
METRICS_PROC_RE = re.compile(
    r"^(?:llamacpp[:_])?requests_processing(?:\{[^}]*\})?\s+([0-9.eE+-]+)",
    re.MULTILINE,
)
METRICS_DEFER_RE = re.compile(
    r"^(?:llamacpp[:_])?requests_deferred(?:\{[^}]*\})?\s+([0-9.eE+-]+)",
    re.MULTILINE,
)
OFFLOAD_LAYERS_RE = re.compile(
    r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU",
    re.IGNORECASE,
)
CUDA_BUFFER_RE = re.compile(
    r"(CUDA\d+)\s+(?:model\s+)?buffer\s+size\s*=\s*([0-9.]+\s*[MG]i?B)",
    re.IGNORECASE,
)
CUDA_DEVICE_RE = re.compile(r"Device\s+\d+:\s*([^\n,]+)")

# Dedicated proxy-free opener for localhost (127.0.0.1) probes so Colab proxy env vars never stall loopback calls.
_LOCAL_HTTP_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def parse_prometheus_metrics(metrics_text: str) -> Tuple[int, int, int]:
    """Parse llama-server `/metrics` total predicted tokens, active slots, and deferred queue."""
    predicted_m = METRICS_PREDICTED_RE.search(metrics_text or "")
    proc_m = METRICS_PROC_RE.search(metrics_text or "")
    defer_m = METRICS_DEFER_RE.search(metrics_text or "")
    predicted_total = int(float(predicted_m.group(1))) if predicted_m else 0
    processing = int(float(proc_m.group(1))) if proc_m else 0
    deferred = int(float(defer_m.group(1))) if defer_m else 0
    return predicted_total, processing, deferred


def inspect_llama_gpu_offload(raw_log_text: str) -> Dict[str, Any]:
    """Parse GPU offloaded layers, CUDA buffer size, and device name from llama_server.log."""
    text = raw_log_text or ""
    off_m = OFFLOAD_LAYERS_RE.search(text)
    buf_m = CUDA_BUFFER_RE.search(text)
    dev_m = CUDA_DEVICE_RE.search(text)

    offloaded: Optional[int] = int(off_m.group(1)) if off_m else None
    total_layers: Optional[int] = int(off_m.group(2)) if off_m else None
    cuda_buffer = f"{buf_m.group(1)}={buf_m.group(2).strip()}" if buf_m else None
    device_name = dev_m.group(1).strip() if dev_m else None
    has_cuda_trace = bool(buf_m or dev_m or ("ggml_cuda" in text.lower()))

    return {
        "offloaded": offloaded,
        "total_layers": total_layers,
        "cuda_buffer": cuda_buffer,
        "device_name": device_name,
        "has_cuda_trace": has_cuda_trace,
    }


_GPU_SNAPSHOT_LOCK = threading.Lock()
_GPU_SNAPSHOT_CACHE: Tuple[float, Dict[str, str]] = (0.0, {})
_WARMUP_STATUS_LOCK = threading.Lock()
_WARMUP_STATUS_BY_PID: Dict[int, str] = {}


def query_gpu_snapshot(
    timeout_sec: float = 1.2,
    max_cache_age_sec: float = 4.0,
) -> Dict[str, str]:
    """Query GPU name, VRAM used/total, temperature, power draw, and driver via nvidia-smi.

    Uses a short TTL cache and tight subprocess timeout so frequent UI status polling never stalls.
    """
    global _GPU_SNAPSHOT_CACHE
    now = time.monotonic()
    if max_cache_age_sec > 0:
        with _GPU_SNAPSHOT_LOCK:
            cached_ts, cached_val = _GPU_SNAPSHOT_CACHE
            if cached_val and (now - cached_ts) < max_cache_age_sec:
                return dict(cached_val)

    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw,driver_version",
        "--format=csv,noheader,nounits",
    ]
    result = {
        "name": "No-GPU/Unknown",
        "mem_used": "0",
        "mem_total": "0",
        "temp_c": "N/A",
        "power_w": "N/A",
        "driver": "N/A",
    }
    try:
        out = subprocess.check_output(
            cmd, text=True, stderr=subprocess.STDOUT, timeout=max(0.3, float(timeout_sec))
        ).strip()
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) >= 6:
            result = {
                "name": parts[0],
                "mem_used": parts[1],
                "mem_total": parts[2],
                "temp_c": parts[3],
                "power_w": parts[4],
                "driver": parts[5],
            }
    except Exception:
        pass

    with _GPU_SNAPSHOT_LOCK:
        _GPU_SNAPSHOT_CACHE = (time.monotonic(), dict(result))
    return result


def pick_free_port(preferred_port: int, exclude_ports: Sequence[int] = (8080,)) -> int:
    """Find an available localhost port starting at preferred_port while skipping excluded ports."""
    excluded = set(int(p) for p in exclude_ports)
    candidate = max(1024, min(65535, int(preferred_port)))
    for offset in range(100):
        port = candidate + offset
        if port > 65535:
            break
        if port in excluded:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"在 {candidate}..{min(65535, candidate + 99)} 范围内未找到可用本地端口")


def detect_cuda_versions() -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]], str]:
    """Detect host nvcc version and driver maximum supported CUDA (major, minor) version."""
    nvcc_ver: Optional[Tuple[int, int]] = None
    driver_cuda_ver: Optional[Tuple[int, int]] = None
    summary_parts: List[str] = []

    try:
        nvcc_out = subprocess.check_output(
            ["nvcc", "--version"], text=True, stderr=subprocess.STDOUT, timeout=5
        )
        m = re.search(r"release\s+(\d+)\.(\d+)", nvcc_out)
        if m:
            nvcc_ver = (int(m.group(1)), int(m.group(2)))
            summary_parts.append(f"nvcc={m.group(1)}.{m.group(2)}")
    except Exception:
        summary_parts.append("nvcc=missing")

    try:
        smi_out = subprocess.check_output(
            ["nvidia-smi"], text=True, stderr=subprocess.STDOUT, timeout=5
        )
        m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", smi_out)
        if m:
            driver_cuda_ver = (int(m.group(1)), int(m.group(2)))
            summary_parts.append(f"driver_cuda={m.group(1)}.{m.group(2)}")
    except Exception:
        summary_parts.append("driver_cuda=unknown")

    return nvcc_ver, driver_cuda_ver, ", ".join(summary_parts)


class RuntimeHealthMonitor:
    """Monitors llama-server liveness, `/metrics` real inference activity, and 2h idle GPU release.

    Supports both real Colab `llama-server` subprocess mode and offline `Mock` mode (`server_proc=None`).
    """

    def __init__(
        self,
        tier: ModelTierSpec,
        server_proc: Optional[subprocess.Popen[Any]],
        server_url: str,
        infer_client: BaseInferenceClient,
        idle_limit_minutes: int,
        logger: StructuredLogger,
        raw_log_path: Path = LLAMA_RAW_LOG_PATH,
    ) -> None:
        self.tier = tier
        self.server_proc = server_proc
        self.server_url = (server_url or "").rstrip("/")
        self.infer_client = infer_client
        self.idle_limit_sec = max(300, int(idle_limit_minutes) * 60)
        self.logger = logger
        self.raw_log_path = raw_log_path

        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._started_mono = time.monotonic()
        self._last_active_mono = self._started_mono
        self._last_predicted_tokens = 0
        self._active_slots = 0
        self._deferred_reqs = 0
        self._cached_gpu: Dict[str, str] = {
            "name": "GPU",
            "mem_used": "0",
            "mem_total": "0",
            "temp_c": "N/A",
            "power_w": "N/A",
            "driver": "N/A",
        }
        self._thread: Optional[threading.Thread] = None
        self._telemetry_thread: Optional[threading.Thread] = None

    @property
    def is_mock_mode(self) -> bool:
        return self.server_proc is None or getattr(self.infer_client, "is_mock", False)

    def scrape_metrics_once(self, timeout_sec: float = 0.8) -> Tuple[int, int, int, bool]:
        """Poll `/metrics` once without resetting idle timer unless real token generation occurs."""
        if self.is_mock_mode:
            pred_total = int(getattr(self.infer_client, "total_predicted_tokens", 0))
            proc_cnt = int(self.infer_client.active_requests)
            with self._lock:
                if proc_cnt > 0 or pred_total > self._last_predicted_tokens:
                    self._last_active_mono = time.monotonic()
                if self.infer_client.last_inference_mono > self._last_active_mono:
                    self._last_active_mono = self.infer_client.last_inference_mono
                self._last_predicted_tokens = max(self._last_predicted_tokens, pred_total)
                self._active_slots = proc_cnt
                self._deferred_reqs = 0
            return pred_total, proc_cnt, 0, True

        assert self.server_proc is not None
        proc_alive = self.server_proc.poll() is None
        if not proc_alive:
            return self._last_predicted_tokens, 0, 0, False

        try:
            req = urllib.request.Request(f"{self.server_url}/metrics", method="GET")
            with _LOCAL_HTTP_OPENER.open(req, timeout=max(0.2, float(timeout_sec))) as resp:
                body = resp.read().decode("utf-8", errors="replace")
            pred_total, proc_cnt, defer_cnt = parse_prometheus_metrics(body)
        except Exception:
            with self._lock:
                return (
                    self._last_predicted_tokens,
                    self._active_slots,
                    self._deferred_reqs,
                    proc_alive,
                )

        with self._lock:
            has_real_activity = (
                proc_cnt > 0
                or defer_cnt > 0
                or pred_total > self._last_predicted_tokens
                or self.infer_client.active_requests > 0
            )
            if has_real_activity:
                self._last_active_mono = time.monotonic()
            if self.infer_client.last_inference_mono > self._last_active_mono:
                self._last_active_mono = self.infer_client.last_inference_mono
            self._last_predicted_tokens = max(self._last_predicted_tokens, pred_total)
            self._active_slots = proc_cnt
            self._deferred_reqs = defer_cnt
        return pred_total, proc_cnt, defer_cnt, proc_alive

    def _ensure_telemetry_thread(self) -> None:
        if self.is_mock_mode:
            return
        if self._telemetry_thread and self._telemetry_thread.is_alive():
            return
        self._telemetry_thread = threading.Thread(
            target=self._telemetry_loop,
            name="acgn-telemetry-poller",
            daemon=True,
        )
        self._telemetry_thread.start()

    def _telemetry_loop(self) -> None:
        """Refresh `/metrics` and `nvidia-smi` off the UI/asyncio thread every 5s."""
        while not self._stop_event.is_set():
            try:
                self.scrape_metrics_once(timeout_sec=0.8)
            except Exception:
                pass
            try:
                gpu = query_gpu_snapshot(timeout_sec=1.0, max_cache_age_sec=4.5)
                with self._lock:
                    self._cached_gpu = dict(gpu)
            except Exception:
                pass
            if self._stop_event.wait(5.0):
                break

    def get_cached_metrics(self) -> Tuple[int, int, int, bool]:
        """0ms non-blocking memory read of latest metrics (safe inside asyncio/UI callbacks)."""
        if self.is_mock_mode:
            return self.scrape_metrics_once()
        self._ensure_telemetry_thread()
        assert self.server_proc is not None
        proc_alive = self.server_proc.poll() is None
        client_active = int(self.infer_client.active_requests)
        with self._lock:
            if client_active > 0:
                self._last_active_mono = time.monotonic()
            if self.infer_client.last_inference_mono > self._last_active_mono:
                self._last_active_mono = self.infer_client.last_inference_mono
            active_slots = max(self._active_slots, client_active) if proc_alive else 0
            return (
                self._last_predicted_tokens,
                active_slots,
                self._deferred_reqs if proc_alive else 0,
                proc_alive,
            )

    @staticmethod
    def _format_remaining_minutes(remain_sec: int) -> str:
        """Format remaining runtime as minute-granularity string (no second-level jitter)."""
        if remain_sec < 60:
            return "<1m 后"
        total_min = remain_sec // 60
        rem_h, rem_m = divmod(total_min, 60)
        if rem_h > 0:
            return f"{rem_h}h {rem_m:02d}m 后"
        return f"{rem_m}m 后"

    def format_status_bar(self, force_refresh: bool = False) -> str:
        if force_refresh and not self.is_mock_mode:
            pred_total, proc_cnt, defer_cnt, proc_alive = self.scrape_metrics_once()
            gpu = query_gpu_snapshot(timeout_sec=1.0, max_cache_age_sec=0.0)
            with self._lock:
                self._cached_gpu = dict(gpu)
        else:
            pred_total, proc_cnt, defer_cnt, proc_alive = self.get_cached_metrics()
            with self._lock:
                gpu = dict(self._cached_gpu)

        if self.is_mock_mode:
            return (
                f"**模型** `{self.tier.tier_id}` ({self.tier.parallel}并发) ｜ "
                f"🟣 **离线 Mock** ｜ "
                f"**显存** `0/0 MiB` ｜ "
                f"**槽位/生成** `{proc_cnt}/{self.tier.parallel}` · `{pred_total} tok`"
            )

        elapsed_sec = max(0.0, time.monotonic() - self._started_mono)
        remain_sec = max(0, int(self.idle_limit_sec - elapsed_sec))
        rem_label = self._format_remaining_minutes(remain_sec)

        pid_val = self.server_proc.pid if self.server_proc else -1
        with _WARMUP_STATUS_LOCK:
            warm_state = _WARMUP_STATUS_BY_PID.get(pid_val, "")
        if proc_alive and warm_state == "warming":
            alive_badge = f"🔥 预热中 (PID {pid_val})"
        elif proc_alive:
            alive_badge = f"🟢 存活 (PID {pid_val})"
        else:
            alive_badge = f"🔴 已退出 (PID {pid_val})"
        queue_suffix = f" (+{defer_cnt} 排队)" if defer_cnt > 0 else ""
        return (
            f"**模型** `{self.tier.tier_id}` ({self.tier.parallel}并发) ｜ "
            f"{alive_badge} ｜ "
            f"**显存** `{gpu['mem_used']}/{gpu['mem_total']} MiB` ({gpu['name']}) ｜ "
            f"**槽位/生成** `{proc_cnt}/{self.tier.parallel}{queue_suffix}` · `{pred_total} tok` ｜ "
            f"**自动停机** `{rem_label}`"
        )

    def read_llama_raw_tail(self, max_lines: int = 80) -> str:
        """Read tail lines of `llama_server.log` for CUDA / VRAM / template diagnostics."""
        if self.is_mock_mode and not self.raw_log_path.exists():
            return "(当前处于本地离线 Mock 模式，未启动真实 llama-server 子进程)"
        if not self.raw_log_path.exists():
            return "(llama-server 原始日志文件尚未生成)"
        try:
            lines = self.raw_log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            tail = lines[-max_lines:]
            safe_tail = [ln[:260] + ("..." if len(ln) > 260 else "") for ln in tail]
            return "\n".join(safe_tail) if safe_tail else "(原始日志当前为空)"
        except Exception as exc:
            return f"(读取原始日志失败: {exc.__class__.__name__})"

    def start_watchdog(self) -> None:
        if self.is_mock_mode:
            return
        self._stop_event.clear()
        self._ensure_telemetry_thread()
        if self._thread and self._thread.is_alive():
            return
        self.scrape_metrics_once()
        self._thread = threading.Thread(
            target=self._watchdog_loop,
            name="acgn-idle-watchdog",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._telemetry_thread and self._telemetry_thread.is_alive():
            self._telemetry_thread.join(timeout=2.0)

    def _watchdog_loop(self) -> None:
        poll_interval = 15.0
        heartbeat_every_n = 40
        tick = 0
        warned_dead = False

        while not self._stop_event.wait(poll_interval):
            tick += 1
            pred_total, proc_cnt, _, proc_alive = self.scrape_metrics_once()
            if not proc_alive and not warned_dead and self.server_proc is not None:
                warned_dead = True
                rc = self.server_proc.poll()
                self.logger.log(
                    "WATCHDOG",
                    f"ALERT | llama-server (PID={self.server_proc.pid}) 已异常退出，exit_code={rc}",
                )

            runtime_sec = max(0.0, time.monotonic() - self._started_mono)

            if tick % heartbeat_every_n == 0:
                self.logger.log(
                    "WATCHDOG",
                    f"HEARTBEAT | alive={proc_alive} | active_slots={proc_cnt} | "
                    f"predicted_tokens_total={pred_total} | "
                    f"uptime={runtime_sec / 60:.1f}/{self.idle_limit_sec / 60:.0f}min",
                )

            if runtime_sec >= self.idle_limit_sec:
                self.logger.log(
                    "WATCHDOG",
                    f"SHUTDOWN | 已运行满 {runtime_sec / 60:.1f} 分钟（硬时长上限，推理不重置），"
                    "正在停止服务并调用 google.colab.runtime.unassign() 结束 Runtime 释放 GPU",
                )
                try:
                    if self.server_proc is not None and self.server_proc.poll() is None:
                        self.server_proc.terminate()
                except Exception:
                    pass
                try:
                    from google.colab import runtime as colab_runtime  # type: ignore

                    colab_runtime.unassign()
                except Exception as exc:
                    self.logger.log(
                        "WATCHDOG",
                        f"unassign() 调用未生效（当前可能不在 Colab 托管环境）: {exc.__class__.__name__}",
                    )
                break


def _extract_archive(archive_path: Path, extract_dir: Path) -> None:
    extract_dir.mkdir(parents=True, exist_ok=True)
    if archive_path.name.lower().endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(extract_dir)
    else:
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(extract_dir)


def _select_companion_cudart(
    assets: Sequence[Dict[str, Any]],
    main_asset_name: str,
    max_supported: Tuple[int, int],
) -> Tuple[Optional[str], Optional[str]]:
    """Match companion `cudart-llama-*` runtime archive within the same GitHub Release."""
    main_ver_m = re.search(r"cuda[-_]?(\d+)(?:\.(\d+))?", main_asset_name.lower())
    main_ver: Optional[Tuple[int, int]] = (
        (int(main_ver_m.group(1)), int(main_ver_m.group(2) or 0)) if main_ver_m else None
    )

    candidates: List[Tuple[Tuple[int, int, int], str, str]] = []
    for asset in assets:
        name = str(asset.get("name") or "")
        low = name.lower()
        url = str(asset.get("browser_download_url") or "")
        if not url or not low.startswith("cudart-"):
            continue
        is_linux_x64 = ("ubuntu" in low or "linux" in low) and ("x64" in low or "x86_64" in low)
        is_archive = low.endswith(".tar.gz") or low.endswith(".tgz") or low.endswith(".zip")
        if not (is_linux_x64 and is_archive):
            continue

        ver_m = re.search(r"cuda[-_]?(\d+)(?:\.(\d+))?", low)
        if ver_m:
            asset_ver = (int(ver_m.group(1)), int(ver_m.group(2) or 0))
            if asset_ver > max_supported:
                continue
            if main_ver and asset_ver == main_ver:
                score = (4, asset_ver[0], asset_ver[1])
            elif main_ver and asset_ver[0] == main_ver[0]:
                score = (3, asset_ver[0], asset_ver[1])
            else:
                score = (1, asset_ver[0], asset_ver[1])
        else:
            score = (2, 0, 0)
        candidates.append((score, name, url))

    if not candidates:
        return None, None
    candidates.sort(key=lambda item: item[0], reverse=True)
    _, best_name, best_url = candidates[0]
    return best_name, best_url


def select_llama_cuda_asset(
    releases: Sequence[Dict[str, Any]],
    nvcc_ver: Optional[Tuple[int, int]],
    driver_cuda_ver: Optional[Tuple[int, int]],
    gpu_name: str = "",
) -> Tuple[str, str, str, Optional[str], Optional[str]]:
    """Select compatible Linux x64 CUDA `llama-server` archive + companion `cudart` (T4 prefers CUDA 12.x)."""
    max_supported = driver_cuda_ver or nvcc_ver or (12, 99)
    prefer_cuda_12 = ("T4" in gpu_name.upper()) or (nvcc_ver is not None and nvcc_ver[0] == 12)
    preferred = (
        nvcc_ver
        if (nvcc_ver and nvcc_ver <= max_supported)
        else ((12, 99) if prefer_cuda_12 else max_supported)
    )

    checked_tags: List[str] = []
    for rel in releases[:5]:
        tag = str(rel.get("tag_name") or "unknown")
        checked_tags.append(tag)
        assets = rel.get("assets") or []
        candidates: List[Tuple[Tuple[int, int, int], str, str]] = []
        for asset in assets:
            name = str(asset.get("name") or "")
            low = name.lower()
            url = str(asset.get("browser_download_url") or "")
            if not url or low.startswith("cudart-"):
                continue
            is_linux_x64 = ("ubuntu" in low or "linux" in low) and (
                "x64" in low or "x86_64" in low
            )
            is_archive = low.endswith(".tar.gz") or low.endswith(".tgz") or low.endswith(".zip")
            if not (is_linux_x64 and "cuda" in low and is_archive):
                continue

            ver_m = re.search(r"cuda[-_]?(\d+)(?:\.(\d+))?", low)
            if ver_m:
                asset_ver = (int(ver_m.group(1)), int(ver_m.group(2) or 0))
                if asset_ver > max_supported:
                    continue
                if prefer_cuda_12 and asset_ver[0] == 12:
                    tier_score = 3
                elif asset_ver[0] == preferred[0]:
                    tier_score = 2
                else:
                    tier_score = 1
                score_key = (tier_score, asset_ver[0], asset_ver[1])
            else:
                score_key = (1, 0, 0)
            candidates.append((score_key, name, url))

        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            _, best_name, best_url = candidates[0]
            cudart_name, cudart_url = _select_companion_cudart(assets, best_name, max_supported)
            return tag, best_name, best_url, cudart_name, cudart_url

    raise RuntimeError(
        f"在 ggml-org/llama.cpp 最近 {len(checked_tags)} 个 Release ({', '.join(checked_tags)}) 中"
        f"未找到兼容当前驱动 CUDA<={max_supported[0]}.{max_supported[1]} 的 Ubuntu x64 CUDA 预编译包；"
        "已按约束拒绝静默降级 CPU。"
    )


def ensure_llama_server_binary(
    logger: StructuredLogger,
    nvcc_ver: Optional[Tuple[int, int]],
    driver_cuda_ver: Optional[Tuple[int, int]],
    gpu_name: str = "",
    bin_cache_dir: Path = BIN_CACHE_DIR,
) -> Tuple[Path, str]:
    """Download & unpack prebuilt CUDA `llama-server` and companion `cudart`, returning `(bin_path, ld_path)`."""
    bin_cache_dir.mkdir(parents=True, exist_ok=True)
    api_url = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=5"
    req = urllib.request.Request(
        api_url,
        headers={"Accept": "application/vnd.github+json", "User-Agent": "acgn-colab-pro/2.0"},
    )
    with urllib.request.urlopen(req, timeout=20.0) as resp:
        releases = json.loads(resp.read().decode("utf-8"))

    tag, asset_name, download_url, cudart_name, cudart_url = select_llama_cuda_asset(
        releases, nvcc_ver=nvcc_ver, driver_cuda_ver=driver_cuda_ver, gpu_name=gpu_name
    )
    extract_dir = bin_cache_dir / f"{tag}_{re.sub(r'[^A-Za-z0-9._-]+', '_', asset_name)}"
    archive_path = bin_cache_dir / asset_name

    if not extract_dir.exists() or not list(extract_dir.rglob("llama-server")):
        t_dl = time.perf_counter()
        with urllib.request.urlopen(
            urllib.request.Request(download_url, headers={"User-Agent": "acgn-colab-pro/2.0"}),
            timeout=180.0,
        ) as resp, open(archive_path, "wb") as out_f:
            shutil.copyfileobj(resp, out_f)
        dl_elapsed = time.perf_counter() - t_dl

        t_ex = time.perf_counter()
        _extract_archive(archive_path, extract_dir)
        ex_elapsed = time.perf_counter() - t_ex
        try:
            archive_path.unlink(missing_ok=True)
        except Exception:
            pass
        logger.log(
            "BIN",
            f"已拉取预编译主包 {asset_name} (tag={tag}) | 下载耗时 {dl_elapsed:.2f}s | 解压耗时 {ex_elapsed:.2f}s",
        )
    else:
        logger.log("BIN", f"命中本地缓存预编译主包 {asset_name} (tag={tag}) | 下载 0.00s | 解压 0.00s")

    if cudart_name and cudart_url:
        cudart_marker = extract_dir / f".cudart_ready_{re.sub(r'[^A-Za-z0-9._-]+', '_', cudart_name)}"
        if not cudart_marker.exists():
            cudart_archive = bin_cache_dir / cudart_name
            t_cd_dl = time.perf_counter()
            with urllib.request.urlopen(
                urllib.request.Request(cudart_url, headers={"User-Agent": "acgn-colab-pro/2.0"}),
                timeout=180.0,
            ) as resp, open(cudart_archive, "wb") as out_f:
                shutil.copyfileobj(resp, out_f)
            cd_dl_elapsed = time.perf_counter() - t_cd_dl

            t_cd_ex = time.perf_counter()
            _extract_archive(cudart_archive, extract_dir)
            cd_ex_elapsed = time.perf_counter() - t_cd_ex
            try:
                cudart_archive.unlink(missing_ok=True)
            except Exception:
                pass
            cudart_marker.write_text(cudart_name, encoding="utf-8")
            logger.log(
                "BIN",
                f"已拉取配套运行库 {cudart_name} (tag={tag}) | 下载耗时 {cd_dl_elapsed:.2f}s | 解压耗时 {cd_ex_elapsed:.2f}s",
            )
        else:
            logger.log("BIN", f"命中本地缓存配套运行库 {cudart_name} (tag={tag})")
    else:
        logger.log(
            "BIN",
            f"WARN | Release {tag} 未发现匹配的 cudart-* 配套包，将依赖系统 CUDA 运行库",
        )

    found_bins = [p for p in extract_dir.rglob("llama-server") if p.is_file()]
    if not found_bins:
        raise FileNotFoundError(f"预编译包 {asset_name} 解压后未找到 llama-server 可执行文件")
    server_bin = found_bins[0]
    server_bin.chmod(server_bin.stat().st_mode | 0o111)

    so_dirs = sorted({str(p.parent.resolve()) for p in extract_dir.rglob("*.so*")})
    for sys_cuda_dir in ("/usr/local/cuda/lib64", "/usr/lib64-nvidia", "/usr/lib/x86_64-linux-gnu"):
        if Path(sys_cuda_dir).exists():
            so_dirs.append(sys_cuda_dir)
    prev_ld = os.environ.get("LD_LIBRARY_PATH", "")
    full_ld_path = ":".join([*so_dirs, prev_ld]).strip(":")
    return server_bin, full_ld_path


def resolve_and_download_gguf(
    spec: ModelTierSpec,
    logger: StructuredLogger,
    model_cache_dir: Path = MODEL_CACHE_DIR,
) -> Path:
    """Resolve GGUF file across primary + fallback HuggingFace repos and download with hf_transfer."""
    from huggingface_hub import hf_hub_download, list_repo_files

    model_cache_dir.mkdir(parents=True, exist_ok=True)
    candidates: List[Tuple[str, str]] = [(spec.repo_id, spec.filename), *spec.fallback_candidates]

    chosen_repo: Optional[str] = None
    chosen_file: Optional[str] = None
    repo_files_cache: Dict[str, List[str]] = {}

    for repo_id, fname in candidates:
        if repo_id not in repo_files_cache:
            try:
                repo_files_cache[repo_id] = list(list_repo_files(repo_id))
            except Exception:
                repo_files_cache[repo_id] = []
        files = repo_files_cache[repo_id]
        if fname in files:
            chosen_repo, chosen_file = repo_id, fname
            break
        lower_map = {f.lower(): f for f in files}
        if fname.lower() in lower_map:
            chosen_repo, chosen_file = repo_id, lower_map[fname.lower()]
            break

    if chosen_repo is None:
        for repo_id, _ in candidates:
            ggufs = [f for f in repo_files_cache.get(repo_id, []) if f.lower().endswith(".gguf")]
            for quant_kw in ("iq4_xs", "iq4xs", "q4_k_m", "q4km"):
                matched = [f for f in ggufs if quant_kw in f.lower()]
                if matched:
                    chosen_repo, chosen_file = repo_id, matched[0]
                    break
            if chosen_repo:
                break

    if not chosen_repo or not chosen_file:
        raise FileNotFoundError(
            f"模型档位 {spec.tier_id} 预检失败：主仓库 {spec.repo_id} 及兜底仓库均未找到可用 GGUF 文件。"
        )

    if (chosen_repo, chosen_file) != (spec.repo_id, spec.filename):
        logger.log(
            "MODEL",
            f"主路径 {spec.repo_id}/{spec.filename} 未命中，已自动切换同档量化 {chosen_repo}/{chosen_file}",
        )

    t0 = time.perf_counter()
    local_path_str = hf_hub_download(
        repo_id=chosen_repo,
        filename=chosen_file,
        local_dir=str(model_cache_dir / spec.tier_id),
    )
    elapsed = max(1e-3, time.perf_counter() - t0)
    local_path = Path(local_path_str)
    size_mb = local_path.stat().st_size / (1024 * 1024)
    speed_mbs = size_mb / elapsed
    logger.log(
        "MODEL",
        f"权重就绪 {chosen_repo}/{chosen_file} | 大小 {size_mb:.1f} MB | "
        f"耗时 {elapsed:.2f}s | 平均速度 {speed_mbs:.1f} MB/s",
    )
    return local_path


def build_llama_server_cmd(
    server_bin: Path,
    model_path: Path,
    spec: ModelTierSpec,
    port: int,
    ld_library_path: str,
) -> List[str]:
    """Probe CLI flags supported by `llama-server` and construct full GPU offload startup command."""
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ld_library_path
    help_text = ""
    try:
        help_text = subprocess.check_output(
            [str(server_bin), "--help"], env=env, text=True, stderr=subprocess.STDOUT, timeout=8
        )
    except Exception:
        pass

    cpu_threads = max(1, min(4, int(os.cpu_count() or 2)))
    cmd = [
        str(server_bin),
        "-m",
        str(model_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "999",
        "-t",
        str(cpu_threads),
        "-np",
        str(spec.parallel),
        "-c",
        str(spec.ctx_size),
        "--cont-batching",
    ]
    if re.search(r"--flash-attn\s+[<\[]?(?:on\|off\|auto|state)", help_text):
        cmd.extend(["--flash-attn", "on"])
    elif "flash-attn" in help_text:
        cmd.extend(["--flash-attn", "on"])
    else:
        cmd.append("-fa")

    if "--jinja" in help_text or not help_text:
        cmd.append("--jinja")
    if "--cache-type-k" in help_text or "-ctk" in help_text or not help_text:
        cmd.extend(["-ctk", "q8_0", "-ctv", "q8_0"])
    if re.search(r"--kv-unified\b|-kvu\b", help_text):
        cmd.append("--kv-unified")
    if re.search(r"--(?:\[no-\]|no-)?mmap\b", help_text) or not help_text:
        cmd.append("--no-mmap")
    if re.search(r"--(?:\[no-\]|no-)warmup\b", help_text):
        cmd.append("--no-warmup")
    cmd.append("--metrics")
    return cmd


def _start_async_warmup(
    proc: subprocess.Popen[Any],
    port: int,
    logger: StructuredLogger,
    timeout_sec: float = 45.0,
) -> threading.Thread:
    """Run non-blocking `max_tokens=1` warmup on a background daemon thread so WebUI starts immediately."""
    pid_val = getattr(proc, "pid", -1)
    with _WARMUP_STATUS_LOCK:
        _WARMUP_STATUS_BY_PID[pid_val] = "warming"

    def _worker() -> None:
        if proc.poll() is not None:
            with _WARMUP_STATUS_LOCK:
                _WARMUP_STATUS_BY_PID[pid_val] = "exited"
            return
        t_warm = time.perf_counter()
        warmup_payload = json.dumps(
            {
                "messages": [{"role": "user", "content": "こんにちは"}],
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": False,
            }
        ).encode("utf-8")
        warmup_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=warmup_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _LOCAL_HTTP_OPENER.open(warmup_req, timeout=max(2.0, float(timeout_sec))) as warm_resp:
                _ = warm_resp.read()
            warm_elapsed = time.perf_counter() - t_warm
            with _WARMUP_STATUS_LOCK:
                _WARMUP_STATUS_BY_PID[pid_val] = "ready"
            logger.log(
                "LOAD",
                f"CUDA 算子与 KV Cache 后台预热完成 (max_tokens=1) | 预热耗时 {warm_elapsed:.2f}s",
            )
        except Exception as warm_exc:
            warm_elapsed = time.perf_counter() - t_warm
            with _WARMUP_STATUS_LOCK:
                _WARMUP_STATUS_BY_PID[pid_val] = "warn"
            if proc.poll() is not None:
                logger.log(
                    "LOAD",
                    f"WARN | llama-server 在后台预热期间退出 (exit_code={proc.poll()}, {warm_elapsed:.2f}s)",
                )
                return
            detail = str(warm_exc).strip().replace("\n", " ")[:160]
            detail_suffix = f": {detail}" if detail else ""
            logger.log(
                "LOAD",
                f"WARN | 后台预热请求异常 ({warm_exc.__class__.__name__}{detail_suffix}, {warm_elapsed:.2f}s)，不影响后续推理",
            )

    t = threading.Thread(target=_worker, name="acgn-llama-warmup", daemon=True)
    t.start()
    return t


def launch_and_wait_llama_server(
    server_bin: Path,
    model_path: Path,
    spec: ModelTierSpec,
    port: int,
    ld_library_path: str,
    logger: StructuredLogger,
    vram_before_mib: int = 0,
    runtime_dir: Path = RUNTIME_DIR,
    raw_log_path: Path = LLAMA_RAW_LOG_PATH,
    pid_file: Path = LLAMA_PID_FILE,
) -> subprocess.Popen[Any]:
    """Launch `llama-server`, verify GPU layer offload > 0, and execute `max_tokens=1` warmup."""
    runtime_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_llama_server_cmd(server_bin, model_path, spec, port, ld_library_path)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ld_library_path

    log_fp = open(raw_log_path, "w", encoding="utf-8", buffering=1)
    t_load = time.perf_counter()
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
        )
    finally:
        log_fp.close()

    pid_file.write_text(str(proc.pid), encoding="utf-8")
    logger.log(
        "LOAD",
        f"已拉起 llama-server (PID={proc.pid}, port={port}, parallel={spec.parallel}, ctx={spec.ctx_size})，"
        "正在轮询 /health 等待权重装载至显存...",
    )

    health_url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + 180.0
    last_log_mono = time.monotonic()

    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            tail = ""
            if raw_log_path.exists():
                tail = "\n".join(raw_log_path.read_text(errors="replace").splitlines()[-25:])
            raise RuntimeError(
                f"llama-server 启动失败提前退出 (exit_code={rc})。原始日志尾部：\n{tail}"
            )
        try:
            with _LOCAL_HTTP_OPENER.open(health_url, timeout=2.0) as resp:
                if resp.status == 200:
                    load_elapsed = time.perf_counter() - t_load
                    raw_log_text = (
                        raw_log_path.read_text(encoding="utf-8", errors="replace")
                        if raw_log_path.exists()
                        else ""
                    )
                    offload_info = inspect_llama_gpu_offload(raw_log_text)
                    vram_after = int(float(query_gpu_snapshot().get("mem_used") or 0))
                    vram_delta = max(0, vram_after - vram_before_mib)

                    off_cnt = offload_info["offloaded"]
                    tot_cnt = offload_info["total_layers"]
                    if off_cnt == 0 or (
                        off_cnt is None
                        and not offload_info["has_cuda_trace"]
                        and vram_delta < 256
                    ):
                        proc.terminate()
                        log_head = (
                            "\n".join(raw_log_text.splitlines()[:30])
                            if raw_log_text
                            else "(llama_server.log 为空)"
                        )
                        raise RuntimeError(
                            f"检测到 llama-server 未将模型卸载至 GPU (offloaded={off_cnt}/{tot_cnt}, "
                            f"vram_delta={vram_delta} MiB)，疑似回退纯 CPU！已阻断启动以防推理百秒超时。\n"
                            f"--- llama_server.log 前 30 行 ---\n{log_head}"
                        )

                    layer_desc = (
                        f"{off_cnt}/{tot_cnt} layers"
                        if (off_cnt is not None and tot_cnt is not None)
                        else f"cuda_verified (VRAM +{vram_delta} MiB)"
                    )
                    buf_desc = offload_info["cuda_buffer"] or f"VRAM_delta=+{vram_delta}MiB"
                    dev_desc = offload_info["device_name"] or "CUDA"
                    logger.log(
                        "LOAD",
                        f"llama-server /health 就绪 (PID={proc.pid}) | 显存装载耗时 {load_elapsed:.2f}s | "
                        f"GPU卸载={layer_desc} | {buf_desc} | Device={dev_desc}",
                    )
                    if off_cnt is not None and tot_cnt is not None and off_cnt < tot_cnt:
                        logger.log(
                            "LOAD",
                            f"WARN | 仅部分层卸载至 GPU ({off_cnt}/{tot_cnt})，存在 CPU 回退层，吞吐将明显下降",
                        )

                    # Trigger non-blocking background warmup (45s ceiling avoids leaving a ghost slot)
                    _start_async_warmup(proc=proc, port=port, logger=logger, timeout_sec=45.0)
                    logger.log(
                        "LOAD",
                        "已触发后台异步预热 (max_tokens=1, timeout=45s)，立即继续启动 WebUI",
                    )
                    return proc
        except urllib.error.HTTPError as http_err:
            if time.monotonic() - last_log_mono >= 5.0:
                last_log_mono = time.monotonic()
                logger.log(
                    "LOAD",
                    f"模型装载中 (HTTP {http_err.code}, 已等待 {time.perf_counter() - t_load:.1f}s)...",
                )
        except RuntimeError:
            raise
        except Exception:
            pass
        time.sleep(0.6)

    proc.terminate()
    raise TimeoutError("等待 llama-server /health 就绪超时 (180s)")


def ensure_python_dependencies(logger: StructuredLogger) -> None:
    """Install missing runtime Python packages in Colab and enable HF_XET_HIGH_PERFORMANCE=1."""
    t0 = time.perf_counter()
    required = {
        "huggingface_hub": "huggingface_hub>=0.24.0",
        "gradio": "gradio>=4.44.0",
        "httpx": "httpx>=0.27.0",
    }
    missing_specs = [
        spec for mod_name, spec in required.items() if importlib.util.find_spec(mod_name) is None
    ]
    if missing_specs:
        logger.log("DEPS", f"正在安装缺失依赖: {', '.join(missing_specs)}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing_specs])
    os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    elapsed = time.perf_counter() - t0
    logger.log(
        "DEPS",
        f"依赖就绪 (installed={len(missing_specs)}, cached={len(required) - len(missing_specs)}) | "
        f"HF_XET_HIGH_PERFORMANCE=1 | 耗时 {elapsed:.2f}s",
    )


def cleanup_previous_session(
    namespace: Optional[Dict[str, Any]] = None,
    logger: Optional[StructuredLogger] = None,
    pid_file: Path = LLAMA_PID_FILE,
) -> None:
    """Clean up previous watchdog, Gradio instance, and orphan `llama-server` PID on notebook cell re-run."""
    ns = namespace if namespace is not None else {}
    old_monitor = ns.get("HEALTH_MONITOR")
    if old_monitor is not None:
        try:
            old_monitor.stop()
        except Exception:
            pass

    old_ui = ns.get("GRADIO_DEMO_APP")
    if old_ui is not None:
        try:
            old_ui.close()
        except Exception:
            pass

    old_proc = ns.get("LLAMA_SERVER_PROC")
    if old_proc is not None and old_proc.poll() is None:
        if logger:
            logger.log(
                "INIT", f"检测到旧 llama-server 进程 PID={old_proc.pid}，正在优雅终止并释放显存..."
            )
        try:
            old_proc.terminate()
            old_proc.wait(timeout=8.0)
        except Exception:
            try:
                old_proc.kill()
            except Exception:
                pass
        time.sleep(1.0)

    if pid_file is not None and pid_file.exists():
        try:
            orphan_pid = int(pid_file.read_text().strip())
            # Verify PID actually belongs to a `llama-server` process before sending SIGTERM
            ps_out = subprocess.check_output(
                ["ps", "-p", str(orphan_pid), "-o", "args="],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
            if "llama-server" in ps_out:
                os.kill(orphan_pid, signal.SIGTERM)
                if logger:
                    logger.log("INIT", f"已清理残留 llama-server 进程 PID={orphan_pid}")
                time.sleep(1.0)
        except Exception:
            pass
        try:
            pid_file.unlink(missing_ok=True)
        except Exception:
            pass


def bootstrap_runtime(
    model_tier: str = "sakura-7b",
    backend_mode: str = "colab",
    llama_port: int = 18080,
    web_ui_port: int = 7860,
    idle_shutdown_minutes: int = 20,
    session_namespace: Optional[Dict[str, Any]] = None,
    runtime_dir: Optional[Path | str] = None,
) -> Tuple[StructuredLogger, BaseInferenceClient, RuntimeHealthMonitor, Optional[subprocess.Popen[Any]], int]:
    """End-to-end bootstrapper for either real Colab GPU (`colab`) or offline (`mock`) mode."""
    rt_dir = resolve_runtime_dir(runtime_dir)
    event_log_path = rt_dir / "app_events.log"
    raw_llama_log = rt_dir / "llama_server.log"
    pid_path = rt_dir / "llama_server.pid"
    is_mock = str(backend_mode).strip().lower() == "mock"

    logger = StructuredLogger(
        log_file=event_log_path if (not is_mock or runtime_dir is not None) else None
    )
    cleanup_previous_session(
        namespace=session_namespace,
        logger=logger,
        pid_file=pid_path if not is_mock else Path("/nonexistent_mock_pid"),
    )
    spec = MODEL_REGISTRY.get(model_tier, MODEL_REGISTRY["sakura-7b"])

    if is_mock:
        logger.log("INIT", f"启动本地离线 Mock 模式 | Tier={spec.tier_id}")
        client: BaseInferenceClient = MockInferenceClient(tier=spec, logger=logger)
        monitor = RuntimeHealthMonitor(
            tier=spec,
            server_proc=None,
            server_url="",
            infer_client=client,
            idle_limit_minutes=idle_shutdown_minutes,
            logger=logger,
            raw_log_path=raw_llama_log,
        )
        logger.log("READY", "Mock 推理客户端与监控器已就绪（零 GPU 消耗）")
        return logger, client, monitor, None, llama_port

    t_cold = time.perf_counter()
    actual_llama_port = pick_free_port(llama_port, exclude_ports=(8080, web_ui_port))
    gpu_init = query_gpu_snapshot()
    nvcc_ver, drv_cuda_ver, cuda_info = detect_cuda_versions()
    logger.log(
        "INIT",
        f"Python={sys.version.split()[0]} | GPU={gpu_init['name']} ({gpu_init['mem_total']} MiB) | "
        f"Driver={gpu_init['driver']} | {cuda_info} | Tier={spec.tier_id} | Port={actual_llama_port}",
    )
    if gpu_init["mem_total"] == "0":
        raise SystemError(
            "未检测到 NVIDIA GPU！请在 Colab 顶部菜单选择 Runtime -> Change runtime type -> T4 GPU 后重试。"
        )

    ensure_python_dependencies(logger)
    t_par_dl = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as dl_pool:
        fut_bin = dl_pool.submit(
            ensure_llama_server_binary,
            logger,
            nvcc_ver=nvcc_ver,
            driver_cuda_ver=drv_cuda_ver,
            gpu_name=gpu_init["name"],
            bin_cache_dir=rt_dir / "bin",
        )
        fut_model = dl_pool.submit(
            resolve_and_download_gguf,
            spec,
            logger,
            model_cache_dir=rt_dir / "models",
        )
        bin_path, ld_path = fut_bin.result()
        model_path = fut_model.result()
    logger.log("INIT", f"预编译引擎与模型权重并行拉取完成 | 合计耗时 {time.perf_counter() - t_par_dl:.2f}s")

    vram_before = int(float(query_gpu_snapshot().get("mem_used") or 0))
    proc = launch_and_wait_llama_server(
        server_bin=bin_path,
        model_path=model_path,
        spec=spec,
        port=actual_llama_port,
        ld_library_path=ld_path,
        logger=logger,
        vram_before_mib=vram_before,
        runtime_dir=rt_dir,
        raw_log_path=raw_llama_log,
        pid_file=pid_path,
    )

    gpu_ready = query_gpu_snapshot()
    logger.log(
        "GPU",
        f"VRAM={gpu_ready['mem_used']}/{gpu_ready['mem_total']} MiB | "
        f"Temp={gpu_ready['temp_c']}°C | Power={gpu_ready['power_w']}W",
    )

    real_client = LlamaServerClient(
        base_url=f"http://127.0.0.1:{actual_llama_port}",
        tier=spec,
        logger=logger,
    )
    monitor = RuntimeHealthMonitor(
        tier=spec,
        server_proc=proc,
        server_url=f"http://127.0.0.1:{actual_llama_port}",
        infer_client=real_client,
        idle_limit_minutes=idle_shutdown_minutes,
        logger=logger,
        raw_log_path=raw_llama_log,
    )
    real_client.metrics_probe = monitor.get_cached_metrics
    monitor.start_watchdog()

    total_cold = time.perf_counter() - t_cold
    logger.log(
        "READY",
        f"冷启动全部完成，总耗时 {total_cold:.2f}s | "
        f"{idle_shutdown_minutes} 分钟定时自动停机看门狗已后台运行（到期自动结束 Runtime，推理不重置）",
    )
    return logger, real_client, monitor, proc, actual_llama_port
