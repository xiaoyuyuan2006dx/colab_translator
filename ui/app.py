"""Formal 5-Tab Gradio private workbench & pure-Python controller for Colab Pro and local Mock mode."""

from __future__ import annotations

import argparse
import asyncio
import base64
import dataclasses
import html
import inspect
import json
import os
import re
import socket
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional, Sequence, Tuple

from clients.inference import BaseInferenceClient
from core.book_io import ParsedBook, parse_book_file
from core.book_pipeline import BookTranslationRunner
from core.chunker import (
    build_document_name_registry,
    extract_candidate_glossary_entries,
    format_glossary_entries,
    format_glossary_note,
    locate_rendered_intervals,
    merge_glossaries,
    parse_glossary,
    resolve_chunk_glossary,
)
from core.config import (
    DECODE_BASELINE,
    DEFAULT_NAMING_POLICY,
    NAMING_POLICY_UI_CHOICES,
    NamingPolicy,
    format_naming_policy_choice,
    parse_naming_policy,
)
from core.logger import StructuredLogger
from core.qc import (
    NON_WS_REGEX,
    ChunkTranslationResult,
    evaluate_qc_flags,
    postprocess_chunk_text,
)
from health.monitor import RuntimeHealthMonitor, bootstrap_runtime, pick_free_port
from storage.glossary_store import WorkGlossaryStore, WorkProfile
from storage.history_store import HistoryTaskSummary, TranslationHistoryStore
from storage.paths import resolve_storage_root


BOOK_EXPORT_FORMAT_CHOICES: List[Tuple[str, str]] = [
    ("纯中文 .epub（保排版）", "zh_epub"),
    ("中日双语 .epub（保排版）", "bi_epub"),
    ("纯中文 .txt", "zh_txt"),
    ("中日双语 .txt", "bi_txt"),
]

BOOK_EXPORT_CHANNEL_CHOICES: List[Tuple[str, str]] = [
    ("浏览器直链下载", "browser"),
    ("转存云盘 / 本地目录", "storage"),
]

_BROWSER_BLOB_DOWNLOAD_JS = r"""
(payloadStr) => {
    if (!payloadStr) return;
    try {
        const data = JSON.parse(payloadStr);
        if (!data || !data.b64 || !data.filename) return;
        const bin = atob(data.b64);
        const len = bin.length;
        const bytes = new Uint8Array(len);
        for (let i = 0; i < len; i++) {
            bytes[i] = bin.charCodeAt(i);
        }
        const blob = new Blob([bytes], { type: data.mime || "application/octet-stream" });
        const url = URL.createObjectURL(blob);
        if (window.__acgnLastBlobUrl) {
            try { URL.revokeObjectURL(window.__acgnLastBlobUrl); } catch (e) {}
        }
        window.__acgnLastBlobUrl = url;

        const a = document.createElement("a");
        a.href = url;
        a.download = data.filename;
        a.style.display = "none";
        document.body.appendChild(a);
        a.click();
        setTimeout(() => { a.remove(); }, 120);

        const mountFallback = () => {
            const slot = document.getElementById("acgn-dl-fallback");
            if (!slot) return;
            slot.innerHTML = "";
            const fb = document.createElement("a");
            fb.href = url;
            fb.download = data.filename;
            fb.className = "acgn-dl-fallback-btn";
            fb.textContent = "⬇️ 若未自动弹出下载，请点此直接保存：" + data.filename;
            slot.appendChild(fb);
        };
        mountFallback();
        setTimeout(mountFallback, 80);
    } catch (err) {
        console.error("[ACGN-DL] Blob download failed:", err);
    }
}
"""

_TOGGLE_THEME_JS = r"""
() => {
    const isDark = !document.body.classList.contains("dark");
    document.body.classList.toggle("dark", isDark);
    document.documentElement.classList.toggle("dark", isDark);
    try { localStorage.setItem("acgn_theme", isDark ? "dark" : "light"); } catch (e) {}
    const btn = document.getElementById("acgn-theme-btn");
    if (btn) btn.textContent = isDark ? "☀" : "☾";
}
"""

_INIT_THEME_JS = r"""
() => {
    let saved = "";
    try { saved = localStorage.getItem("acgn_theme") || ""; } catch (e) {}
    const isDark = saved === "dark";
    document.body.classList.toggle("dark", isDark);
    document.documentElement.classList.toggle("dark", isDark);
    const btn = document.getElementById("acgn-theme-btn");
    if (btn) btn.textContent = isDark ? "☀" : "☾";
}
"""

UI_CUSTOM_CSS = """
:root {
    /* 4-Surface Color Semantics: Writable (#FFF) > Read-Only (#F2F4F8) > Shell (#E6EAF0); Meta = transparent */
    --bg-input: #FFFFFF;
    --bd-input: #C4CCD9;
    --bg-readonly: #F2F4F8;
    --bd-ro: #DCE2EC;
    --bg-meta: transparent;
    --bd-meta: #E3E7EF;
    --bg-shell: #E6EAF0;
    --bg-canvas: #F7F8FB;
    --text-main: #181C24;
    --text-meta: #586070;
    --accent: #4B55B5;
    --accent-hover: #3D469B;
    --accent-bg: #ECEEFE;
    --accent-src: #C96A88;
    --ok: #16794F;
    --warn: #9A5B00;
    --warn-bg: #FEF3C7;
    --warn-bd: #D97706;
    --err: #B83232;
    --err-bg: #FDF2F2;
    --err-bd: #E5AAAA;
    --acgn-font: "Noto Sans SC", "PingFang SC", "Hiragino Sans", "Yu Gothic", "Hiragino Kaku Gothic ProN", "Microsoft YaHei", sans-serif;
}
.dark {
    /* Refined Neutral Charcoal Dark Palette (Linear / Apple Dark inspired — no muddy blue-gray) */
    --bg-input: #222730;
    --bd-input: #3B4454;
    --bg-readonly: #181C22;
    --bd-ro: #272D38;
    --bg-meta: transparent;
    --bd-meta: #252A34;
    --bg-shell: #0D0F12;
    --bg-canvas: #13161B;
    --text-main: #F0F3F8;
    --text-meta: #99A3B5;
    --accent: #5B8DEF;
    --accent-hover: #719EF5;
    --accent-bg: rgba(91, 141, 239, 0.16);
    --accent-src: #E086A2;
    --ok: #34D399;
    --warn: #FBBF24;
    --warn-bg: rgba(251, 191, 36, 0.18);
    --warn-bd: #F59E0B;
    --err: #F87171;
    --err-bg: rgba(248, 113, 113, 0.14);
    --err-bd: rgba(248, 113, 113, 0.42);
    /* Override Gradio 4/5 built-in tokens cleanly */
    --body-background-fill: #13161B;
    --body-text-color: #F0F3F8;
    --body-text-color-subdued: #99A3B5;
    --background-fill-primary: #222730;
    --background-fill-secondary: #181C22;
    --block-background-fill: #181C22;
    --block-border-color: #272D38;
    --block-label-background-fill: transparent;
    --block-label-text-color: #99A3B5;
    --block-title-text-color: #99A3B5;
    --input-background-fill: #222730;
    --input-background-fill-focus: #272D38;
    --input-border-color: #3B4454;
    --border-color-primary: #272D38;
    --border-color-accent: #5B8DEF;
    --checkbox-background-color: #222730;
    --checkbox-label-background-fill: #1C2028;
    --checkbox-label-text-color: #F0F3F8;
    --table-even-background-fill: #181C22;
    --table-odd-background-fill: #14171D;
    --table-border-color: #252A34;
    --table-row-focus: rgba(91, 141, 239, 0.16);
}

/* Remove Gradio's muddy gray/blue-gray label pill background globally */
.gradio-container span[data-testid="block-info"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 0 4px 0 !important;
    margin: 0 !important;
    border-radius: 0 !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    color: var(--text-meta) !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    display: block !important;
}

/* Overscroll Containment + Unrestricted Wheel Scrolling Anywhere on Page */
html {
    overscroll-behavior: none !important;
    overflow-y: auto !important;
    overflow-x: clip !important;
    scrollbar-gutter: stable !important;
    height: auto !important;
}
body {
    overscroll-behavior: none !important;
    margin: 0 !important;
    padding: 0 !important;
    height: auto !important;
    min-height: 100vh !important;
    overflow: visible !important;
    background-color: var(--bg-canvas) !important;
    color: var(--text-main) !important;
    font-family: var(--acgn-font) !important;
}
gradio-app {
    overflow: visible !important;
    height: auto !important;
}

/* Edge-to-Edge Full-Bleed Workbench with Top Offset for Fixed Sticky Header */
.gradio-container {
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
    margin: 0 !important;
    padding: 92px 0 18px 0 !important;
    background-color: var(--bg-canvas) !important;
    box-sizing: border-box !important;
    overflow: visible !important;
}
.gradio-container > .main,
.gradio-container .tabs,
.gradio-container .tabitem,
.gradio-container .tabitem > div {
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
    box-sizing: border-box !important;
    overflow: visible !important;
}
.gradio-container .tabitem {
    padding: 0 !important;
    border: none !important;
    background: transparent !important;
}

/* True Sticky/Fixed Word-Style Topbar + Always-Visible Telemetry Bar (Larger Crisp Typography) */
.acgn-sticky-header {
    position: fixed !important;
    top: 0 !important;
    left: 0 !important;
    right: 0 !important;
    z-index: 200 !important;
    width: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    gap: 0 !important;
    background: var(--bg-shell) !important;
    border: none !important;
    border-top: 2px solid var(--accent) !important;
    border-bottom: 1px solid var(--bd-input) !important;
    border-radius: 0 !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08) !important;
}
.acgn-sticky-header .acgn-sticky-header {
    position: static !important;
    border: none !important;
    box-shadow: none !important;
}
.acgn-ribbon-row {
    display: grid !important;
    grid-template-columns: minmax(0, 1fr) 264px 36px 36px 76px !important;
    gap: 8px !important;
    align-items: center !important;
    min-height: 54px !important;
    padding: 6px 16px !important;
    border-bottom: 1px solid var(--bd-meta) !important;
    background: var(--bg-input) !important;
    width: 100% !important;
    box-sizing: border-box !important;
    overflow: visible !important;
}
.acgn-ribbon-row > * {
    min-width: 0 !important;
    width: 100% !important;
}
.acgn-brand-md,
.acgn-brand-md > div,
.acgn-brand-md .prose {
    margin: 0 !important;
    padding: 0 !important;
    border: none !important;
    background: transparent !important;
}
.acgn-brand-md p {
    margin: 0 !important;
    font-size: 15px !important;
    line-height: 1.35 !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    color: var(--text-main) !important;
}
.acgn-brand-md strong {
    color: var(--accent) !important;
    font-weight: 700 !important;
    font-size: 19px !important;
    letter-spacing: -0.01em !important;
}
.acgn-brand-md code {
    background: var(--accent-bg) !important;
    color: var(--accent) !important;
    border: 1px solid color-mix(in srgb, var(--accent) 28%, transparent) !important;
    padding: 2px 9px !important;
    border-radius: 5px !important;
    font-size: 15px !important;
    font-weight: 700 !important;
    white-space: nowrap !important;
    display: inline-block !important;
}

/* Minimal 34x34 Icon Controls for Google Incognito SVG & Theme Toggle with Hover Tooltips */
.acgn-incog-wrap {
    position: relative !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    width: 34px !important;
    height: 34px !important;
    min-width: 34px !important;
    min-height: 34px !important;
    padding: 0 !important;
    border-radius: 6px !important;
    border: 1px solid var(--bd-input) !important;
    background: var(--bg-input) !important;
    transition: background 0.15s ease, border-color 0.15s ease !important;
    cursor: pointer !important;
    overflow: visible !important;
}
.acgn-incog-wrap > *,
.acgn-incog-wrap .block,
.acgn-incog-wrap .wrap,
.acgn-incog-wrap label {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    margin: 0 !important;
    padding: 0 !important;
    width: 100% !important;
    height: 100% !important;
    min-height: 0 !important;
}
.acgn-incog-wrap::before {
    content: "";
    position: absolute;
    top: 50%;
    left: 50%;
    width: 19px;
    height: 19px;
    transform: translate(-50%, -50%);
    z-index: 3;
    pointer-events: none;
    background-repeat: no-repeat;
    background-position: center;
    background-size: 19px 19px;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='%23586070'%3E%3Cpath d='M12 4.5c-2.6 0-4.2.5-4.7 2.2L6.2 10.5H2.5a.75.75 0 0 0 0 1.5h19a.75.75 0 0 0 0-1.5h-3.7l-1.1-3.8C16.2 5 14.6 4.5 12 4.5zm-4.5 9a3.25 3.25 0 1 0 3.16 4h2.68a3.25 3.25 0 1 0 3.16-4 3.25 3.25 0 0 0-3.16 2.5h-2.68A3.25 3.25 0 0 0 7.5 13.5zm0 1.5a1.75 1.75 0 1 1 0 3.5 1.75 1.75 0 0 1 0-3.5zm9 0a1.75 1.75 0 1 1 0 3.5 1.75 1.75 0 0 1 0-3.5z'/%3E%3C/svg%3E");
    transition: opacity 0.15s ease;
}
.dark .acgn-incog-wrap::before {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='%2399A3B5'%3E%3Cpath d='M12 4.5c-2.6 0-4.2.5-4.7 2.2L6.2 10.5H2.5a.75.75 0 0 0 0 1.5h19a.75.75 0 0 0 0-1.5h-3.7l-1.1-3.8C16.2 5 14.6 4.5 12 4.5zm-4.5 9a3.25 3.25 0 1 0 3.16 4h2.68a3.25 3.25 0 1 0 3.16-4 3.25 3.25 0 0 0-3.16 2.5h-2.68A3.25 3.25 0 0 0 7.5 13.5zm0 1.5a1.75 1.75 0 1 1 0 3.5 1.75 1.75 0 0 1 0-3.5zm9 0a1.75 1.75 0 1 1 0 3.5 1.75 1.75 0 0 1 0-3.5z'/%3E%3C/svg%3E");
}
.acgn-incog-wrap input[type="checkbox"] {
    position: absolute !important;
    inset: 0 !important;
    width: 100% !important;
    height: 100% !important;
    opacity: 0 !important;
    margin: 0 !important;
    cursor: pointer !important;
    z-index: 4 !important;
}
.acgn-incog-wrap label,
.acgn-incog-wrap label span {
    margin: 0 !important;
    padding: 0 !important;
    width: 100% !important;
    height: 100% !important;
    font-size: 0 !important;
    color: transparent !important;
    cursor: pointer !important;
}
.acgn-incog-wrap:hover {
    background: var(--bg-readonly) !important;
}
.acgn-incog-wrap:hover::before {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='%23181C24'%3E%3Cpath d='M12 4.5c-2.6 0-4.2.5-4.7 2.2L6.2 10.5H2.5a.75.75 0 0 0 0 1.5h19a.75.75 0 0 0 0-1.5h-3.7l-1.1-3.8C16.2 5 14.6 4.5 12 4.5zm-4.5 9a3.25 3.25 0 1 0 3.16 4h2.68a3.25 3.25 0 1 0 3.16-4 3.25 3.25 0 0 0-3.16 2.5h-2.68A3.25 3.25 0 0 0 7.5 13.5zm0 1.5a1.75 1.75 0 1 1 0 3.5 1.75 1.75 0 0 1 0-3.5zm9 0a1.75 1.75 0 1 1 0 3.5 1.75 1.75 0 0 1 0-3.5z'/%3E%3C/svg%3E");
}
.dark .acgn-incog-wrap:hover::before {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='%23F0F3F8'%3E%3Cpath d='M12 4.5c-2.6 0-4.2.5-4.7 2.2L6.2 10.5H2.5a.75.75 0 0 0 0 1.5h19a.75.75 0 0 0 0-1.5h-3.7l-1.1-3.8C16.2 5 14.6 4.5 12 4.5zm-4.5 9a3.25 3.25 0 1 0 3.16 4h2.68a3.25 3.25 0 1 0 3.16-4 3.25 3.25 0 0 0-3.16 2.5h-2.68A3.25 3.25 0 0 0 7.5 13.5zm0 1.5a1.75 1.75 0 1 1 0 3.5 1.75 1.75 0 0 1 0-3.5zm9 0a1.75 1.75 0 1 1 0 3.5 1.75 1.75 0 0 1 0-3.5z'/%3E%3C/svg%3E");
}
.acgn-incog-wrap:has(input:checked) {
    background: var(--warn-bg) !important;
    border: 1.5px solid var(--warn-bd) !important;
    box-shadow: 0 0 0 2px color-mix(in srgb, var(--warn-bd) 24%, transparent) !important;
}
.acgn-incog-wrap:has(input:checked)::before {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='%239A5B00'%3E%3Cpath d='M12 4.5c-2.6 0-4.2.5-4.7 2.2L6.2 10.5H2.5a.75.75 0 0 0 0 1.5h19a.75.75 0 0 0 0-1.5h-3.7l-1.1-3.8C16.2 5 14.6 4.5 12 4.5zm-4.5 9a3.25 3.25 0 1 0 3.16 4h2.68a3.25 3.25 0 1 0 3.16-4 3.25 3.25 0 0 0-3.16 2.5h-2.68A3.25 3.25 0 0 0 7.5 13.5zm0 1.5a1.75 1.75 0 1 1 0 3.5 1.75 1.75 0 0 1 0-3.5zm9 0a1.75 1.75 0 1 1 0 3.5 1.75 1.75 0 0 1 0-3.5z'/%3E%3C/svg%3E");
}
.dark .acgn-incog-wrap:has(input:checked)::before {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='%23FBBF24'%3E%3Cpath d='M12 4.5c-2.6 0-4.2.5-4.7 2.2L6.2 10.5H2.5a.75.75 0 0 0 0 1.5h19a.75.75 0 0 0 0-1.5h-3.7l-1.1-3.8C16.2 5 14.6 4.5 12 4.5zm-4.5 9a3.25 3.25 0 1 0 3.16 4h2.68a3.25 3.25 0 1 0 3.16-4 3.25 3.25 0 0 0-3.16 2.5h-2.68A3.25 3.25 0 0 0 7.5 13.5zm0 1.5a1.75 1.75 0 1 1 0 3.5 1.75 1.75 0 0 1 0-3.5zm9 0a1.75 1.75 0 1 1 0 3.5 1.75 1.75 0 0 1 0-3.5z'/%3E%3C/svg%3E");
}
.acgn-incog-wrap:hover::after {
    content: "无痕模式：本次跳过历史库写入，并禁止向云盘/本地落盘导出";
    position: absolute;
    top: calc(100% + 8px);
    right: 0;
    z-index: 300;
    width: 244px;
    padding: 7px 10px;
    border-radius: 6px;
    background: #0D0F12;
    color: #F0F3F8;
    border: 1px solid #2C3340;
    font-size: 12px;
    line-height: 1.45;
    font-weight: 400;
    white-space: normal;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.30);
    pointer-events: none;
}
.acgn-icon-btn {
    position: relative !important;
    width: 34px !important;
    min-width: 34px !important;
    height: 34px !important;
    min-height: 34px !important;
    padding: 0 !important;
    font-size: 16px !important;
    line-height: 1 !important;
}
.acgn-icon-btn:hover::after {
    content: "切换浅色 / 暗色主题";
    position: absolute;
    top: calc(100% + 8px);
    right: 0;
    z-index: 300;
    padding: 5px 9px;
    border-radius: 6px;
    background: #0D0F12;
    color: #F0F3F8;
    border: 1px solid #2C3340;
    font-size: 12px;
    white-space: nowrap;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.30);
    pointer-events: none;
}

/* Always-Visible 34px Static Telemetry Strip (No Vertical Scrollbar) */
.acgn-telemetry-strip {
    background: var(--bg-shell) !important;
    border: none !important;
    border-radius: 0 !important;
    padding: 0 16px !important;
    margin: 0 !important;
    height: 34px !important;
    display: flex !important;
    align-items: center !important;
    overflow-x: auto !important;
    overflow-y: hidden !important;
    box-shadow: none !important;
    box-sizing: border-box !important;
}
.acgn-telemetry-strip .acgn-telemetry-strip,
.acgn-telemetry-strip > div,
.acgn-telemetry-strip .prose,
.acgn-telemetry-strip .md {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    margin: 0 !important;
    box-shadow: none !important;
    width: 100% !important;
    min-width: 0 !important;
    overflow: hidden !important;
    overflow-y: hidden !important;
}
.acgn-telemetry-strip p {
    margin: 0 !important;
    font-size: 13.5px !important;
    line-height: 1.35 !important;
    color: var(--text-main) !important;
    white-space: nowrap !important;
    font-variant-numeric: tabular-nums !important;
}
.acgn-telemetry-strip code {
    background: var(--bg-input) !important;
    color: var(--accent) !important;
    border: 1px solid var(--bd-input) !important;
    padding: 1px 6px !important;
    border-radius: 4px !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    white-space: nowrap !important;
}

/* Flat Word-Style Tab Strip (Fixed 168px Slots — Zero Horizontal Shift on Tab Switch) */
.gradio-container .tab-nav,
.gradio-container [role="tablist"] {
    display: grid !important;
    grid-template-columns: repeat(5, 168px) !important;
    justify-content: start !important;
    align-items: stretch !important;
    background: var(--bg-input) !important;
    border: none !important;
    border-bottom: 1px solid var(--bd-meta) !important;
    border-radius: 0 !important;
    padding: 0 12px !important;
    gap: 2px !important;
    box-shadow: none !important;
    width: 100% !important;
    box-sizing: border-box !important;
    overflow-x: auto !important;
    overflow-y: hidden !important;
}
.gradio-container .tab-nav button,
.gradio-container [role="tablist"] button[role="tab"] {
    width: 168px !important;
    min-width: 168px !important;
    max-width: 168px !important;
    flex: 0 0 168px !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    box-sizing: border-box !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    padding: 9px 10px !important;
    margin: 0 !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    color: var(--text-meta) !important;
    background: transparent !important;
    box-shadow: none !important;
    outline: none !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
}
.gradio-container [role="tablist"] button[role="tab"]::after {
    display: none !important;
}
.gradio-container .tab-nav button:hover,
.gradio-container [role="tablist"] button[role="tab"]:hover {
    background: var(--bg-readonly) !important;
    color: var(--text-main) !important;
}
.gradio-container .tab-nav button.selected,
.gradio-container [role="tablist"] button[role="tab"][aria-selected="true"],
.gradio-container [role="tablist"] button[role="tab"].selected {
    background: var(--accent-bg) !important;
    color: var(--accent) !important;
    border: none !important;
    border-bottom: 2px solid var(--accent) !important;
    font-weight: 700 !important;
    outline: none !important;
}

/* Asymmetric Grids: `align-items: start` prevents Accordion expansion from deforming sibling panes */
.acgn-quick-top {
    display: grid !important;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) 276px !important;
    gap: 0 !important;
    align-items: start !important;
    width: 100% !important;
    border-bottom: 1px solid var(--bd-meta) !important;
}
.acgn-quick-top > * { min-width: 0 !important; width: 100% !important; }

.acgn-quick-bottom {
    display: grid !important;
    grid-template-columns: minmax(0, 5fr) minmax(0, 7fr) !important;
    gap: 0 !important;
    align-items: start !important;
    width: 100% !important;
}
.acgn-quick-bottom > * { min-width: 0 !important; width: 100% !important; }

.acgn-book-grid {
    display: grid !important;
    grid-template-columns: 310px minmax(0, 1fr) 292px !important;
    gap: 0 !important;
    align-items: start !important;
    width: 100% !important;
}
.acgn-book-grid > * { min-width: 0 !important; width: 100% !important; }

.acgn-glossary-grid {
    display: grid !important;
    grid-template-columns: minmax(0, 1fr) 310px !important;
    gap: 0 !important;
    align-items: start !important;
    width: 100% !important;
}
.acgn-glossary-grid > * { min-width: 0 !important; width: 100% !important; }

.acgn-split-2 {
    display: grid !important;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) !important;
    gap: 10px !important;
    align-items: start !important;
    width: 100% !important;
}
.acgn-split-2 > * { min-width: 0 !important; width: 100% !important; }

.acgn-rail-cta {
    display: grid !important;
    grid-template-columns: minmax(0, 1fr) 64px !important;
    gap: 6px !important;
    width: 100% !important;
}
.acgn-refine-bar {
    display: grid !important;
    grid-template-columns: 140px minmax(0, 1fr) 114px 114px !important;
    gap: 8px !important;
    align-items: center !important;
    width: 100% !important;
}
.acgn-refine-bar > * { min-width: 0 !important; width: 100% !important; }

.acgn-toolbar-3 {
    display: grid !important;
    grid-template-columns: minmax(0, 1.5fr) minmax(0, 1fr) minmax(0, 1.1fr) !important;
    gap: 8px !important;
    width: 100% !important;
}
/* Pixel-aligned inline input/dropdown + button bars (Tab 3 & Tab 4) */
.acgn-inline-bar {
    display: grid !important;
    grid-template-columns: minmax(0, 1fr) 156px 116px !important;
    gap: 8px !important;
    align-items: center !important;
    width: 100% !important;
}
.acgn-inline-bar > * { min-width: 0 !important; width: 100% !important; }
.acgn-inline-bar-2 {
    display: grid !important;
    grid-template-columns: minmax(0, 1fr) 116px !important;
    gap: 8px !important;
    align-items: center !important;
    width: 100% !important;
}
.acgn-inline-bar-2 > * { min-width: 0 !important; width: 100% !important; }
.acgn-chap-head {
    display: grid !important;
    grid-template-columns: minmax(0, 1fr) 64px 64px !important;
    gap: 6px !important;
    align-items: center !important;
    width: 100% !important;
}
.acgn-scan-head {
    display: grid !important;
    grid-template-columns: minmax(0, 1fr) auto !important;
    gap: 8px !important;
    align-items: center !important;
    width: 100% !important;
    margin: 2px 0 4px 0 !important;
}
.acgn-scan-head > * { min-width: 0 !important; }
.acgn-scan-head button {
    width: auto !important;
    min-width: 0 !important;
    white-space: nowrap !important;
    padding: 0 10px !important;
    height: 28px !important;
    min-height: 28px !important;
    font-size: 12px !important;
    line-height: 1 !important;
}
.acgn-scan-status {
    margin: 0 0 6px 0 !important;
    font-size: 12px !important;
    line-height: 1.4 !important;
    color: var(--text-sub) !important;
}

/* Panes & Semantic Surfaces */
.acgn-pane-src,
.acgn-pane-zh {
    padding: 10px 14px 14px 14px !important;
    border-right: 1px solid var(--bd-meta) !important;
    border-radius: 0 !important;
    background: var(--bg-canvas) !important;
}
.acgn-pane-src {
    box-shadow: inset 0 2px 0 var(--accent-src) !important;
}
.acgn-pane-zh {
    box-shadow: inset 0 2px 0 var(--accent) !important;
}
.acgn-pane-main {
    padding: 12px 14px !important;
    background: var(--bg-canvas) !important;
    border-right: 1px solid var(--bd-meta) !important;
    border-radius: 0 !important;
}
.acgn-rail {
    padding: 12px !important;
    background: var(--bg-shell) !important;
    border-radius: 0 !important;
    gap: 0 !important;
}
.acgn-rail-left {
    padding: 12px !important;
    background: var(--bg-shell) !important;
    border-right: 1px solid var(--bd-meta) !important;
    border-radius: 0 !important;
    gap: 8px !important;
}
/* Crisp hairline dividers between Right-Rail Parameter Sections */
.acgn-rail-section {
    padding: 9px 0 !important;
    border-top: 1px solid var(--bd-input) !important;
    margin-top: 6px !important;
    background: transparent !important;
}
.acgn-rail-section:first-child {
    border-top: none !important;
    padding-top: 0 !important;
    margin-top: 0 !important;
}

/* Surface ③: Static Non-Scrollable Transparent Meta / Status Strip (Single-Line Height Preserved) */
.acgn-meta-line {
    background: transparent !important;
    border: none !important;
    border-bottom: 1px solid var(--bd-meta) !important;
    border-radius: 0 !important;
    padding: 2px 2px 6px 2px !important;
    margin: 0 0 6px 0 !important;
    height: 28px !important;
    min-height: 28px !important;
    display: flex !important;
    align-items: center !important;
    box-shadow: none !important;
    overflow: hidden !important;
    overflow-y: hidden !important;
    box-sizing: border-box !important;
}
.acgn-meta-line .acgn-meta-line,
.acgn-meta-line > div,
.acgn-meta-line .prose,
.acgn-meta-line .md {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    margin: 0 !important;
    box-shadow: none !important;
    width: 100% !important;
    min-width: 0 !important;
    overflow: hidden !important;
    overflow-y: hidden !important;
    max-height: 100% !important;
}
.acgn-meta-line p {
    margin: 0 !important;
    font-size: 12.5px !important;
    line-height: 1.3 !important;
    color: var(--text-meta) !important;
    font-variant-numeric: tabular-nums !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
}
.acgn-meta-wrap {
    height: auto !important;
    min-height: 24px !important;
    overflow: visible !important;
    overflow-y: visible !important;
}
.acgn-meta-wrap > div,
.acgn-meta-wrap .prose,
.acgn-meta-wrap .md {
    overflow: visible !important;
    overflow-y: visible !important;
    max-height: none !important;
}
.acgn-meta-wrap p {
    white-space: normal !important;
}
.acgn-sec-title,
.acgn-sec-title > div,
.acgn-sec-title .prose {
    margin: 0 !important;
    padding: 0 !important;
    background: transparent !important;
    border: none !important;
}
.acgn-sec-title p {
    margin: 0 !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    color: var(--text-meta) !important;
}

/* Surface ① Writable Input vs Surface ② Read-Only Display */
.acgn-write textarea,
.acgn-write-sm textarea {
    font-family: var(--acgn-font) !important;
    font-size: 15px !important;
    line-height: 1.85 !important;
    letter-spacing: 0.015em !important;
    padding: 10px 12px !important;
    background: var(--bg-input) !important;
    border: 1px solid var(--bd-input) !important;
    border-radius: 6px !important;
    color: var(--text-main) !important;
    resize: none !important;
}
.acgn-write textarea:focus,
.acgn-write-sm textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px color-mix(in srgb, var(--accent) 18%, transparent) !important;
}
.acgn-readonly textarea,
.acgn-readonly-sm textarea {
    font-family: var(--acgn-font) !important;
    font-size: 15px !important;
    line-height: 1.85 !important;
    letter-spacing: 0.015em !important;
    padding: 10px 12px !important;
    background: var(--bg-readonly) !important;
    border: 1px dashed var(--bd-ro) !important;
    border-radius: 6px !important;
    color: var(--text-main) !important;
    resize: none !important;
}
.acgn-write textarea,
.acgn-readonly textarea {
    height: 336px !important;
    min-height: 336px !important;
    max-height: 336px !important;
}
.acgn-write-sm textarea,
.acgn-readonly-sm textarea {
    height: 168px !important;
    min-height: 168px !important;
    max-height: 168px !important;
}
.acgn-mono textarea {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
    font-size: 12px !important;
    line-height: 1.45 !important;
    background: var(--bg-readonly) !important;
    border: 1px dashed var(--bd-ro) !important;
    height: 340px !important;
    min-height: 340px !important;
    max-height: 340px !important;
    resize: none !important;
}

/* Single-Layer Solid Bordered Dropdowns & Inline Inputs (Zero Double-Box / Gray Label Block!) */
.gradio-container .form:has(> .acgn-solid-dd),
.acgn-rail .form,
.acgn-rail-left .form,
.acgn-solid-dd,
.acgn-solid-dd .block,
.acgn-solid-dd label,
.acgn-solid-dd .container,
.acgn-solid-dd .wrap {
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    padding: 0 !important;
}
.acgn-solid-dd .wrap-inner {
    background: var(--bg-input) !important;
    border: 1px solid var(--bd-input) !important;
    border-radius: 6px !important;
    min-height: 34px !important;
    height: 34px !important;
    padding: 0 8px !important;
    box-sizing: border-box !important;
}
.acgn-solid-dd .secondary-wrap {
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    min-height: 0 !important;
}
.acgn-solid-dd input {
    padding-right: 26px !important;
    text-overflow: ellipsis !important;
    color: var(--text-main) !important;
    background: transparent !important;
}
.acgn-solid-input input,
.acgn-solid-input textarea {
    background: var(--bg-input) !important;
    border: 1px solid var(--bd-input) !important;
    border-radius: 6px !important;
    min-height: 36px !important;
    color: var(--text-main) !important;
}
.acgn-compact-upload {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
}
.acgn-compact-upload .upload-container,
.acgn-compact-upload button[aria-label*="upload"] {
    height: 116px !important;
    min-height: 116px !important;
    max-height: 116px !important;
    padding: 6px 12px 14px 12px !important;
    margin: 0 !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 2px !important;
    background: var(--accent-bg) !important;
    border: 1.5px dashed var(--accent) !important;
    border-radius: 8px !important;
    color: var(--accent) !important;
    font-size: 12.5px !important;
    line-height: 1.3 !important;
    cursor: pointer !important;
    transition: background 0.15s ease, border-style 0.15s ease !important;
    box-sizing: border-box !important;
}
.acgn-compact-upload button[aria-label*="upload"] > div {
    transform: translateY(-4px) !important;
}
.acgn-footer {
    width: 100% !important;
    margin-top: 14px !important;
    padding: 10px 16px 4px 16px !important;
    border-top: 1px solid var(--bd-meta) !important;
    background: transparent !important;
}
.acgn-footer .acgn-footer,
.acgn-footer > div,
.acgn-footer .prose {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    margin: 0 !important;
    width: 100% !important;
}
.acgn-footer p {
    margin: 0 !important;
    text-align: center !important;
    font-size: 12px !important;
    color: var(--text-meta) !important;
    letter-spacing: 0.015em !important;
}
.acgn-compact-upload button[aria-label*="upload"]:hover {
    background: color-mix(in srgb, var(--accent) 22%, transparent) !important;
    border-style: solid !important;
}
.acgn-compact-upload svg {
    width: 20px !important;
    height: 20px !important;
    color: var(--accent) !important;
    margin-bottom: 2px !important;
}
.acgn-glossary-table thead th,
.acgn-glossary-table thead th * {
    pointer-events: none !important;
    user-select: none !important;
    cursor: default !important;
}
.acgn-compact-form {
    gap: 5px !important;
}
.acgn-compact-form .acgn-solid-input input {
    min-height: 32px !important;
    height: 32px !important;
    padding: 4px 8px !important;
}
.dark .gradio-container ul.options,
.dark .gradio-container .options {
    background: var(--bg-input) !important;
    border: 1px solid var(--bd-input) !important;
    color: var(--text-main) !important;
}
.dark .gradio-container .options li:hover,
.dark .gradio-container .options li.selected {
    background: var(--accent-bg) !important;
    color: #FFFFFF !important;
}
.acgn-chapter-list {
    max-height: 240px !important;
    overflow-y: auto !important;
    padding: 6px 8px !important;
    background: var(--bg-input) !important;
    border: 1px solid var(--bd-input) !important;
    border-radius: 6px !important;
}

/* Soft Luminous QC Dots (No Clown-Nose Emojis!) + Narrow Segment & Time Columns */
.acgn-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 999px;
    margin-right: 6px;
    vertical-align: middle;
}
.acgn-dot-ok {
    background: #22C55E;
    box-shadow: 0 0 6px rgba(34, 197, 94, 0.65);
}
.acgn-dot-err {
    background: #EF4444;
    box-shadow: 0 0 6px rgba(239, 68, 68, 0.70);
}
.acgn-bi-table table {
    table-layout: fixed !important;
    width: 100% !important;
}
.acgn-bi-table th:nth-child(1),
.acgn-bi-table td:nth-child(1) {
    width: 74px !important;
    white-space: nowrap !important;
}
.acgn-bi-table th:nth-child(4),
.acgn-bi-table td:nth-child(4) {
    width: 68px !important;
    text-align: right !important;
    white-space: nowrap !important;
}

/* Harmonized Buttons (36px standard, 30px sm) */
.gradio-container button.primary,
.gradio-container button.secondary,
.gradio-container button.stop {
    white-space: nowrap !important;
    height: 36px !important;
    min-height: 36px !important;
    padding: 0 12px !important;
    font-size: 13px !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    border-radius: 6px !important;
}
.gradio-container button.sm {
    height: 30px !important;
    min-height: 30px !important;
    font-size: 12.5px !important;
    padding: 0 10px !important;
}
.gradio-container button.primary {
    background: var(--accent) !important;
    border: 1px solid var(--accent) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 6px color-mix(in srgb, var(--accent) 28%, transparent) !important;
}
.gradio-container button.primary:hover {
    background: var(--accent-hover) !important;
    border-color: var(--accent-hover) !important;
}
.gradio-container button.secondary {
    background: var(--bg-input) !important;
    border: 1px solid var(--bd-input) !important;
    color: var(--text-main) !important;
    font-weight: 500 !important;
}
.gradio-container button.secondary:hover {
    background: var(--bg-readonly) !important;
}
.gradio-container button.stop {
    background: var(--err-bg) !important;
    border: 1px solid var(--err-bd) !important;
    color: var(--err) !important;
    font-weight: 600 !important;
}
.gradio-container button.stop:hover {
    background: var(--err) !important;
    border-color: var(--err) !important;
    color: #FFFFFF !important;
}

/* Crisp Checkbox & Radio Borders */
.gradio-container input[type="checkbox"],
.gradio-container input[type="radio"] {
    border: 1.5px solid var(--bd-input) !important;
    background-color: var(--bg-input) !important;
}
.gradio-container input[type="checkbox"]:checked,
.gradio-container input[type="radio"]:checked {
    border-color: var(--accent) !important;
    background-color: var(--accent) !important;
}

.acgn-dl-slot { margin-top: 6px; }
.acgn-dl-fallback-btn {
    display: inline-block;
    padding: 7px 14px;
    border-radius: 6px;
    background: var(--accent);
    color: #ffffff !important;
    text-decoration: none !important;
    font-size: 12.5px;
    font-weight: 600;
}
.acgn-dl-fallback-btn:hover { background: var(--accent-hover); }
.acgn-hidden-bridge {
    display: none !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: hidden !important;
}

@media (max-width: 980px) {
    .acgn-ribbon-row,
    .acgn-quick-top,
    .acgn-quick-bottom,
    .acgn-book-grid,
    .acgn-glossary-grid,
    .acgn-refine-bar,
    .acgn-inline-bar {
        grid-template-columns: minmax(0, 1fr) !important;
    }
}
"""


def _build_ui_theme(gr_module: Any) -> Any:
    """Create a soft paper-toned theme compatible with Gradio 4.44+ and 5.x."""
    try:
        themes = getattr(gr_module, "themes", None)
        soft_cls = getattr(themes, "Soft", None)
        if soft_cls is None:
            return None
        return soft_cls(
            primary_hue="slate",
            secondary_hue="rose",
            neutral_hue="stone",
        )
    except Exception:
        return None


@dataclasses.dataclass
class QuickSessionState:
    """In-memory state of the active quick-translation / bilingual-refinement session."""

    history_task_id: Optional[str] = None
    work_id: str = "default"
    work_title: str = "默认通用作品"
    naming_policy: str = DEFAULT_NAMING_POLICY.value
    mode: str = "parallel"
    normalize_quotes: bool = True
    yuri_pronoun_alert: bool = True
    extra_glossary_text: str = ""
    source_jp_text: str = ""
    chunks: List[ChunkTranslationResult] = dataclasses.field(default_factory=list)
    # Tracks `(chapter_index, orig_chunk_index, chapter_title)` for each item in `chunks`
    chunk_origins: List[Tuple[int, int, str]] = dataclasses.field(default_factory=list)


def _preview_line(text: str, max_len: int = 44) -> str:
    flat = (text or "").replace("\r", " ").replace("\n", " ⏎ ").strip()
    if len(flat) <= max_len:
        return flat
    return flat[: max_len - 1] + "…"


class WorkbenchController:
    """Decoupled UI business controller testable without launching a browser."""

    def __init__(
        self,
        infer_client: BaseInferenceClient,
        health_monitor: RuntimeHealthMonitor,
        logger: StructuredLogger,
        glossary_store: WorkGlossaryStore,
        history_store: TranslationHistoryStore,
        book_runner: BookTranslationRunner,
        storage_desc: str,
        default_chunk_chars: int = 500,
    ) -> None:
        self.infer_client = infer_client
        self.health_monitor = health_monitor
        self.logger = logger
        self.glossary_store = glossary_store
        self.history_store = history_store
        self.book_runner = book_runner
        self.storage_desc = storage_desc
        self.default_chunk_chars = max(150, int(default_chunk_chars))

        self._lock = threading.RLock()
        self.quick_session = QuickSessionState()

    # ------------------------------------------------------------------
    # Shared Formatting & Metadata Helpers
    # ------------------------------------------------------------------
    def count_jp_chars_markdown(self, text: str) -> str:
        total_len = len(text or "")
        non_ws_len = len(NON_WS_REGEX.findall(text or ""))
        est_chunks = (
            max(1, (non_ws_len + self.default_chunk_chars - 1) // self.default_chunk_chars)
            if non_ws_len
            else 0
        )
        return (
            f"📊 实时字数：**{total_len}** 字符（非空白 **{non_ws_len}** 字，"
            f"按 ~{self.default_chunk_chars} 字切分预计约 **{est_chunks}** 段）"
        )

    def scan_candidate_names_for_text(
        self,
        jp_text: str,
        work_id: str,
        existing_extra_text: str = "",
    ) -> Tuple[str, str]:
        """Deterministically scan Japanese text for candidate character names & append to extra glossary."""
        if not (jp_text or "").strip():
            return existing_extra_text or "", "⚠️ 请先粘贴日文原文后再扫描。"
        profile = (
            self.glossary_store.get_work(work_id)
            or self.glossary_store.ensure_default_work()
        )
        existing_extra = parse_glossary(existing_extra_text or "", source="manual")
        existing_all = merge_glossaries(existing_extra, profile.entries)
        candidates = extract_candidate_glossary_entries(
            jp_text,
            existing_entries=existing_all,
            max_candidates=24,
        )
        if not candidates:
            return (
                existing_extra_text or "",
                "ℹ️ 未发现新的候选人名（已有条目均在作品库或临时表中）。",
            )
        appended_block = format_glossary_entries(candidates)
        base = (existing_extra_text or "").strip()
        merged_text = f"{base}\n{appended_block}" if base else appended_block
        return (
            merged_text,
            f"✅ 新增 **{len(candidates)}** 条候选人名（可直接修改中间列译名或删除误检）",
        )

    def scan_candidate_names_for_book(
        self,
        book_file: Any,
        selected_chapters: Optional[Sequence[str]],
        work_id: str,
        existing_extra_text: str = "",
    ) -> Tuple[str, str]:
        """Scan uploaded .txt/.epub (selected chapters or full book) for candidate character names."""
        file_path = getattr(book_file, "name", book_file)
        if not file_path:
            return existing_extra_text or "", "⚠️ 请先上传日文原书后再扫描。"
        try:
            book: ParsedBook = parse_book_file(str(file_path))
        except Exception as exc:
            return existing_extra_text or "", f"⚠️ 解析原书失败：{exc}"
        selected_set = {str(x) for x in (selected_chapters or [])}
        target_chapters = (
            [
                ch
                for ch in book.chapters
                if str(ch.chapter_index) in selected_set or ch.title in selected_set
            ]
            if selected_set
            else list(book.chapters)
        )
        combined_text = "\n\n".join(ch.jp_text for ch in target_chapters if ch.jp_text)
        if not combined_text.strip():
            return existing_extra_text or "", "⚠️ 所选章节为空，未扫描到文本。"
        profile = (
            self.glossary_store.get_work(work_id)
            or self.glossary_store.ensure_default_work()
        )
        existing_extra = parse_glossary(existing_extra_text or "", source="manual")
        existing_all = merge_glossaries(existing_extra, profile.entries)
        candidates = extract_candidate_glossary_entries(
            combined_text,
            existing_entries=existing_all,
            max_candidates=24,
        )
        if not candidates:
            return (
                existing_extra_text or "",
                "ℹ️ 未发现新的候选人名（已有条目均在作品库或临时表中）。",
            )
        appended_block = format_glossary_entries(candidates)
        base = (existing_extra_text or "").strip()
        merged_text = f"{base}\n{appended_block}" if base else appended_block
        return (
            merged_text,
            f"✅ 新增 **{len(candidates)}** 条候选人名（可直接修改中间列译名或删除误检）",
        )

    def format_runtime_overview(self, incognito: bool = False) -> str:
        incog_badge = (
            "🕵️ **已开启无痕模式**（本次快翻与整书任务均不写入 SQLite 历史库与云盘导出目录）"
            if incognito
            else f"💾 **正常持久化** — `{self.storage_desc}`"
        )
        return (
            f"- **模型档位**：`{self.infer_client.tier.tier_id}`（{self.infer_client.tier.description}，"
            f"上下文 `{self.infer_client.tier.ctx_size}`，并发槽位 `{self.infer_client.tier.parallel}`）\n"
            f"- **数据存储状态**：{incog_badge}\n"
            f"- **隐私安全红线**：`app_events.log` 与内存日志环形缓冲仅记录段号、字符数、耗时与质检标签，"
            "绝不落盘任何日文原文、中文译文或术语词条。"
        )

    def get_work_dropdown_choices(self) -> List[Tuple[str, str]]:
        short_policy_map = {
            NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS.value: "原名+称呼",
            NamingPolicy.KEEP_JP_NAMES_ONLY.value: "仅留原名",
            NamingPolicy.ZH_LOCALIZED.value: "中文化",
        }
        works = self.glossary_store.list_works()
        return [
            (
                f"{w.title} · {len(w.entries)}词条 · {short_policy_map.get(w.naming_policy, w.naming_policy)}",
                w.work_id,
            )
            for w in works
        ]

    def get_work_entries_rows(self, work_id: str) -> List[List[str]]:
        profile = self.glossary_store.get_work(work_id) or self.glossary_store.ensure_default_work()
        return [[e.src, e.dst, format_glossary_note(e)] for e in profile.entries]

    @staticmethod
    def build_bilingual_table_rows(chunks: Sequence[ChunkTranslationResult]) -> List[List[str]]:
        rows: List[List[str]] = []
        for c in chunks:
            if c.flags:
                tip = html.escape(", ".join(c.flags), quote=True)
                dot_html = f'<span class="acgn-dot acgn-dot-err" title="{tip}"></span>'
            else:
                dot_html = '<span class="acgn-dot acgn-dot-ok" title="质检通过"></span>'
            rows.append(
                [
                    f"{dot_html}#{c.index + 1}",
                    _preview_line(c.src_text, 44),
                    _preview_line(c.text, 44),
                    f"{c.elapsed_sec:.2f}",
                ]
            )
        return rows

    @staticmethod
    def build_chunk_dropdown_choices(chunks: Sequence[ChunkTranslationResult]) -> List[str]:
        return [f"#{c.index + 1}" for c in chunks]

    @staticmethod
    def assemble_session_zh(
        chunks: Sequence[ChunkTranslationResult],
        chunk_origins: Optional[Sequence[Tuple[int, int, str]]] = None,
    ) -> str:
        total = len(chunks)
        if total == 0:
            return ""
        zh_parts: List[str] = []
        last_chap: Optional[int] = None
        for idx, c in enumerate(chunks):
            chap_idx = 0
            chap_title = ""
            if chunk_origins and idx < len(chunk_origins):
                chap_idx, _, chap_title = chunk_origins[idx]
            if last_chap is not None and chap_idx != last_chap:
                zh_parts.append("\n\n")
            if chap_title and chap_idx != last_chap:
                first_jp = c.src_text.lstrip().splitlines()[0].strip() if c.src_text.strip() else ""
                if first_jp != chap_title.strip():
                    zh_parts.append(f"【{chap_title.strip()}】\n")
            last_chap = chap_idx
            sep = c.trailing_sep or ("\n" if idx < total - 1 else "")
            zh_parts.append(c.text)
            zh_parts.append(sep)
        return "".join(zh_parts).strip("\n")

    # ------------------------------------------------------------------
    # Tab 1: Quick Translate & Single-Chunk Retune / Manual Edit
    # ------------------------------------------------------------------
    async def stream_quick_translate(
        self,
        jp_text: str,
        work_id: str,
        naming_policy_choice: str,
        extra_glossary_text: str,
        mode_choice: str,
        normalize_quotes: bool,
        yuri_pronoun_alert: bool,
        incognito: bool,
    ) -> AsyncGenerator[
        Tuple[
            str,
            str,
            List[List[str]],
            List[str],
            Optional[str],
            str,
            str,
            str,
            str,
            str,
        ],
        None,
    ]:
        """Async generator yielding Tab 1 streaming updates + initial selected chunk state."""
        raw_len = len(jp_text or "")
        non_ws_len = len(NON_WS_REGEX.findall(jp_text or ""))
        mode_key = "serial" if str(mode_choice).startswith("serial") else "parallel"
        policy = parse_naming_policy(naming_policy_choice)
        work_profile = (
            self.glossary_store.get_work(work_id) or self.glossary_store.ensure_default_work()
        )

        self.logger.log(
            "ENTRY",
            f"收到前端快翻请求 | raw_chars={raw_len} | non_ws_chars={non_ws_len} | "
            f"mode={mode_key} | policy={policy.value} | incognito={bool(incognito)}",
        )

        if non_ws_len == 0:
            yield (
                "⚠️ 请输入待翻译的日文原文后再点击开始翻译",
                "",
                [],
                [],
                None,
                "尚未生成分段",
                "",
                "",
                self.logger.dump_text(),
                self.health_monitor.format_status_bar(),
            )
            return

        with self._lock:
            self.quick_session = QuickSessionState(
                history_task_id=None,
                work_id=work_profile.work_id,
                work_title=work_profile.title,
                naming_policy=policy.value,
                mode=mode_key,
                normalize_quotes=bool(normalize_quotes),
                yuri_pronoun_alert=bool(yuri_pronoun_alert),
                extra_glossary_text=extra_glossary_text or "",
                source_jp_text=jp_text,
                chunks=[],
                chunk_origins=[],
            )

        yield (
            f"🚀 请求已抵达后端（非空白 {non_ws_len} 字，模式：{mode_key}，策略：{policy.value}），正在切分段落...",
            "",
            [],
            [],
            None,
            "正在推理中...",
            "",
            "",
            self.logger.dump_text(),
            self.health_monitor.format_status_bar(),
        )

        t0 = time.perf_counter()
        final_chunks: List[ChunkTranslationResult] = []
        final_zh = ""
        last_banner = ""

        async for ev in self.infer_client.translate_document_stream_events(
            raw_jp_text=jp_text,
            raw_glossary=extra_glossary_text or "",
            glossary_entries=work_profile.entries,
            naming_policy=policy,
            mode=mode_key,
            chunk_max_chars=self.default_chunk_chars,
            normalize_quotes=bool(normalize_quotes),
            yuri_pronoun_alert=bool(yuri_pronoun_alert),
            heartbeat_interval_sec=1.5,
        ):
            completed_so_far = [r for r in ev.results if r is not None]
            with self._lock:
                self.quick_session.chunks = list(completed_so_far)
                self.quick_session.chunk_origins = [(0, c.index, "") for c in completed_so_far]
            table_rows = self.build_bilingual_table_rows(completed_so_far)
            last_banner = ev.progress_banner
            final_zh = ev.assembled_text
            if ev.done:
                final_chunks = completed_so_far
            else:
                yield (
                    ev.progress_banner,
                    ev.assembled_text,
                    table_rows,
                    [],
                    None,
                    f"已完成 {len(completed_so_far)} 段，全部完成后可逐段点选精修...",
                    "",
                    "",
                    self.logger.dump_text(),
                    self.health_monitor.format_status_bar(),
                )

        elapsed = time.perf_counter() - t0
        task_title_hint = f"{work_profile.title} 快翻 ({non_ws_len}字)"
        saved_task_id = self.history_store.record_quick_task(
            title=task_title_hint,
            work_id=work_profile.work_id,
            work_title=work_profile.title,
            model_tier=self.infer_client.tier.tier_id,
            naming_policy=policy.value,
            mode=mode_key,
            normalize_quotes=bool(normalize_quotes),
            yuri_pronoun_alert=bool(yuri_pronoun_alert),
            extra_glossary_text=extra_glossary_text or "",
            source_jp_text=jp_text,
            assembled_zh_text=final_zh,
            chunks=final_chunks,
            elapsed_sec=elapsed,
            incognito=bool(incognito),
        )

        with self._lock:
            self.quick_session = QuickSessionState(
                history_task_id=saved_task_id,
                work_id=work_profile.work_id,
                work_title=work_profile.title,
                naming_policy=policy.value,
                mode=mode_key,
                normalize_quotes=bool(normalize_quotes),
                yuri_pronoun_alert=bool(yuri_pronoun_alert),
                extra_glossary_text=extra_glossary_text or "",
                source_jp_text=jp_text,
                chunks=list(final_chunks),
                chunk_origins=[(0, c.index, "") for c in final_chunks],
            )

        dd_choices = self.build_chunk_dropdown_choices(final_chunks)
        first_choice = dd_choices[0] if dd_choices else None
        sel_info, sel_jp, sel_zh = self.inspect_chunk_by_label(first_choice)
        persist_badge = "（🕵️ 无痕未落盘）" if incognito else "（💾 已同步保存历史）"

        yield (
            f"{last_banner} {persist_badge}",
            final_zh,
            self.build_bilingual_table_rows(final_chunks),
            dd_choices,
            first_choice,
            sel_info,
            sel_jp,
            sel_zh,
            self.logger.dump_text(),
            self.health_monitor.format_status_bar(),
        )

    def inspect_chunk_by_label(self, chunk_label: Optional[str]) -> Tuple[str, str, str]:
        """Return `(info_markdown, jp_text, zh_text)` for `#N` chunk label."""
        with self._lock:
            chunks = self.quick_session.chunks
            if not chunks or not chunk_label:
                return "尚未选择分段", "", ""
            raw_num = str(chunk_label).lstrip("#").strip()
            matched_chunk: Optional[ChunkTranslationResult] = None
            try:
                target_idx = int(raw_num) - 1
                for item in chunks:
                    if item.index == target_idx:
                        matched_chunk = item
                        break
            except ValueError:
                pass
            if matched_chunk is None:
                matched_chunk = chunks[0]

            c = matched_chunk
            flags_desc = ", ".join(c.flags) if c.flags else "无异常告警"
            sync_desc = (
                f"关联历史记录 `{self.quick_session.history_task_id}`"
                if self.quick_session.history_task_id
                else "当前为无痕/未落盘会话"
            )
            info = (
                f"**当前选中：第 `#{c.index + 1}` 段** ｜ 原文 `{c.src_chars}` 字 ｜ "
                f"命中/锁定词条 `{c.matched_terms}` 项 ｜ 质检：`{flags_desc}` ｜ {sync_desc}"
            )
            return info, c.src_text, c.text

    async def retune_selected_chunk(
        self,
        chunk_label: Optional[str],
        temperature: float,
        frequency_penalty: float,
        single_extra_glossary: str,
        naming_policy_choice: str,
        normalize_quotes: bool,
        yuri_pronoun_alert: bool,
        incognito: bool,
    ) -> Tuple[str, List[List[str]], str, str, str, str]:
        """Retranslate one selected chunk with custom sampling params & sync full text + SQLite history."""
        with self._lock:
            sess = self.quick_session
            if not sess.chunks or not chunk_label:
                raise ValueError("当前没有可重翻的分段，请先完成一次快翻或从历史记录回载")
            idx = int(str(chunk_label).lstrip("#").strip()) - 1
            if idx < 0 or idx >= len(sess.chunks):
                raise ValueError(f"无效的段号: {chunk_label}")
            target_chunk = sess.chunks[idx]
            chap_idx, orig_chunk_idx, _ = (
                sess.chunk_origins[idx]
                if idx < len(sess.chunk_origins)
                else (0, idx, "")
            )
            prev_zh = ""
            if idx > 0:
                prev_chap = (
                    sess.chunk_origins[idx - 1][0]
                    if (idx - 1) < len(sess.chunk_origins)
                    else 0
                )
                if prev_chap == chap_idx:
                    prev_zh = sess.chunks[idx - 1].text[-150:]
            work_profile = (
                self.glossary_store.get_work(sess.work_id)
                or self.glossary_store.ensure_default_work()
            )
            session_extra_entries = parse_glossary(sess.extra_glossary_text, source="manual")
            base_glossary = merge_glossaries(session_extra_entries, work_profile.entries)

        policy = parse_naming_policy(naming_policy_choice or sess.naming_policy)
        session_full_jp = "\n".join(c.src_text for c in sess.chunks if c.src_text)
        retune_registry = build_document_name_registry(
            session_full_jp,
            manual_entries=merge_glossaries(
                parse_glossary(single_extra_glossary or "", source="manual"),
                base_glossary,
            ),
            naming_policy=policy,
        )
        updated = await self.infer_client.retranslate_single_chunk(
            chunk_index=idx,
            jp_text=target_chunk.src_text,
            trailing_sep=target_chunk.trailing_sep,
            prev_jp_context=target_chunk.prev_jp_context,
            prev_zh_context=prev_zh,
            base_glossary=base_glossary,
            extra_glossary_text=single_extra_glossary or "",
            naming_policy=policy,
            temperature=float(temperature),
            frequency_penalty=float(frequency_penalty),
            normalize_quotes=bool(normalize_quotes),
            yuri_pronoun_alert=bool(yuri_pronoun_alert),
            allow_retry=False,
            registry=retune_registry,
        )

        with self._lock:
            self.quick_session.chunks[idx] = updated
            assembled = self.assemble_session_zh(
                self.quick_session.chunks, self.quick_session.chunk_origins
            )
            rows = self.build_bilingual_table_rows(self.quick_session.chunks)
            task_id = self.quick_session.history_task_id

        db_chunk = dataclasses.replace(updated, index=orig_chunk_idx)
        self.history_store.update_single_chunk(
            task_id=task_id,
            chunk_index=orig_chunk_idx,
            updated_chunk=db_chunk,
            chapter_index=chap_idx,
            incognito=bool(incognito),
        )
        info, _, zh_now = self.inspect_chunk_by_label(f"#{idx + 1}")
        return (
            assembled,
            rows,
            f"✅ 已独立重翻第 #{idx + 1} 段 | {info}",
            zh_now,
            self.logger.dump_text(),
            self.health_monitor.format_status_bar(),
        )

    def save_manual_chunk_edit(
        self,
        chunk_label: Optional[str],
        edited_zh_text: str,
        naming_policy_choice: str,
        normalize_quotes: bool,
        yuri_pronoun_alert: bool,
        incognito: bool,
        single_extra_glossary: str = "",
    ) -> Tuple[str, List[List[str]], str, str]:
        """Save user's manual edits on a single chunk and sync full text + SQLite history."""
        with self._lock:
            sess = self.quick_session
            if not sess.chunks or not chunk_label:
                raise ValueError("当前没有可编辑的分段")
            idx = int(str(chunk_label).lstrip("#").strip()) - 1
            if idx < 0 or idx >= len(sess.chunks):
                raise ValueError(f"无效的段号: {chunk_label}")
            orig = sess.chunks[idx]
            chap_idx, orig_chunk_idx, _ = (
                sess.chunk_origins[idx]
                if idx < len(sess.chunk_origins)
                else (0, idx, "")
            )
            work_profile = (
                self.glossary_store.get_work(sess.work_id)
                or self.glossary_store.ensure_default_work()
            )
            base_glossary = merge_glossaries(
                parse_glossary(single_extra_glossary, source="manual"),
                parse_glossary(sess.extra_glossary_text, source="manual"),
                work_profile.entries,
            )

        policy = parse_naming_policy(naming_policy_choice or sess.naming_policy)
        session_full_jp = "\n".join(c.src_text for c in sess.chunks if c.src_text)
        doc_registry = build_document_name_registry(
            session_full_jp,
            manual_entries=base_glossary,
            naming_policy=policy,
        )
        plan = resolve_chunk_glossary(
            orig.src_text,
            base_glossary,
            naming_policy=policy,
            registry=doc_registry,
        )
        edited_intervals = locate_rendered_intervals(edited_zh_text, plan)
        processed_zh, male_flag = postprocess_chunk_text(
            edited_zh_text,
            normalize_quotes=bool(normalize_quotes),
            yuri_pronoun_alert=bool(yuri_pronoun_alert),
            protected_spans=plan.soft_protected_spans,
            protected_intervals=edited_intervals,
        )
        qc_flags = evaluate_qc_flags(
            orig.src_text, processed_zh, protected_spans=plan.soft_protected_spans,
            protected_intervals=edited_intervals,
        )
        if male_flag:
            qc_flags.append("male_pronoun_detected")

        updated = dataclasses.replace(
            orig,
            text=processed_zh,
            flags=qc_flags,
        )
        with self._lock:
            self.quick_session.chunks[idx] = updated
            assembled = self.assemble_session_zh(
                self.quick_session.chunks, self.quick_session.chunk_origins
            )
            rows = self.build_bilingual_table_rows(self.quick_session.chunks)
            task_id = self.quick_session.history_task_id

        db_chunk = dataclasses.replace(updated, index=orig_chunk_idx)
        self.history_store.update_single_chunk(
            task_id=task_id,
            chunk_index=orig_chunk_idx,
            updated_chunk=db_chunk,
            chapter_index=chap_idx,
            incognito=bool(incognito),
        )
        info, _, zh_now = self.inspect_chunk_by_label(f"#{idx + 1}")
        return assembled, rows, f"💾 已保存第 #{idx + 1} 段手动精修 | {info}", zh_now

    # ------------------------------------------------------------------
    # Tab 2: Book Upload, Chapter Selection, Async Execution & Export
    # ------------------------------------------------------------------
    def handle_book_upload(
        self, file_obj: Any
    ) -> Tuple[str, List[Tuple[str, str]], List[str]]:
        """Parse uploaded `.txt` / `.epub` and return `(summary_md, chapter_choices_str, selected_str)`."""
        if file_obj is None:
            self.book_runner.clear_book()
            return "", [], []
        file_path = Path(file_obj.name if hasattr(file_obj, "name") else str(file_obj))
        book: ParsedBook = parse_book_file(file_path)
        self.book_runner.load_book(book)

        total_chars = sum(c.char_count for c in book.chapters)
        choices = [
            (f"[{c.chapter_index + 1}] {c.title}（{c.char_count} 字）", str(c.chapter_index))
            for c in book.chapters
        ]
        default_selected = [str(c.chapter_index) for c in book.chapters]
        summary = (
            f"📖 **已载入《{book.title}》**（格式：`{book.source_type}` ｜ 探测编码：`{book.encoding}` ｜ "
            f"共 `{len(book.chapters)}` 章 ｜ 合计非空白 `{total_chars}` 字）"
        )
        self.logger.log(
            "BOOK",
            f"UPLOAD_PARSED | type={book.source_type} | encoding={book.encoding} | "
            f"chapters={len(book.chapters)} | total_chars={total_chars}",
        )
        return summary, choices, default_selected

    def start_book_background_job(
        self,
        selected_indices: Sequence[Any],
        work_id: str,
        naming_policy_choice: str,
        mode_choice: str,
        extra_glossary_text: str,
        normalize_quotes: bool,
        yuri_pronoun_alert: bool,
        incognito: bool,
    ) -> str:
        work_profile = (
            self.glossary_store.get_work(work_id) or self.glossary_store.ensure_default_work()
        )
        mode_key = "serial" if str(mode_choice).startswith("serial") else "parallel"
        policy = parse_naming_policy(naming_policy_choice)
        snap = self.book_runner.start_background(
            selected_chapter_indices=[int(i) for i in (selected_indices or [])],
            work_id=work_profile.work_id,
            work_title=work_profile.title,
            work_glossary=work_profile.entries,
            extra_glossary_text=extra_glossary_text or "",
            naming_policy=policy,
            mode=mode_key,
            chunk_max_chars=self.default_chunk_chars,
            normalize_quotes=bool(normalize_quotes),
            yuri_pronoun_alert=bool(yuri_pronoun_alert),
            incognito=bool(incognito),
        )
        return snap.format_markdown()

    def export_book_unified(
        self, fmt: str, channel: str, incognito: bool = False
    ) -> Tuple[str, str, str]:
        """Unified export entry point dispatching to browser Blob download or Drive/local storage."""
        if str(channel or "browser").strip().lower() == "storage":
            return self.save_book_export_to_storage(fmt, incognito=bool(incognito)), "", ""
        return self.prepare_browser_download(fmt)

    def save_book_export_to_storage(self, fmt: str, incognito: bool = False) -> str:
        """Channel 1: Save exported book to Drive/local `exports/` dir (blocked in incognito)."""
        try:
            out_path = self.book_runner.export_to_storage(fmt, incognito=bool(incognito))
            size_kb = out_path.stat().st_size / 1024.0
            self.logger.log(
                "BOOK",
                f"EXPORT | channel=storage | fmt={fmt} | size_bytes={out_path.stat().st_size}",
            )
            return (
                f"💾 **已转存至持久化目录**：`{out_path}`"
                f"（`{size_kb:.1f} KB` ｜ 存储位置：{self.storage_desc}）"
            )
        except PermissionError as exc:
            self.logger.log("BOOK", f"EXPORT_BLOCKED_INCOGNITO | channel=storage | fmt={fmt}")
            return f"🕵️ **{exc}**"
        except Exception as exc:
            self.logger.log("ERROR", f"BOOK_EXPORT_STORAGE | exc={exc.__class__.__name__}")
            return f"⚠️ 转存失败：{exc}"

    def prepare_browser_download(self, fmt: str) -> Tuple[str, str, str]:
        """Channel 2: Build in-memory Base64 payload for browser Blob download (bypasses `/file=`).

        Returns `(status_markdown, json_payload_for_js, fallback_slot_html)`.
        """
        try:
            filename, mime_type, raw_bytes = self.book_runner.export_bytes(fmt)
            b64_data = base64.b64encode(raw_bytes).decode("ascii")
            payload = json.dumps(
                {
                    "filename": filename,
                    "mime": mime_type,
                    "b64": b64_data,
                    "size_bytes": len(raw_bytes),
                    "nonce": time.time_ns(),
                },
                ensure_ascii=False,
            )
            size_kb = len(raw_bytes) / 1024.0
            self.logger.log(
                "BOOK",
                f"EXPORT | channel=browser_blob | fmt={fmt} | size_bytes={len(raw_bytes)}",
            )
            status_md = (
                f"✅ **已发起浏览器直链下载**：`{filename}`"
                f"（`{size_kb:.1f} KB` ｜ 纯内存直推，绕开代理 `/file=` 断流，无痕模式亦零落盘）"
            )
            fallback_html = '<div id="acgn-dl-fallback" class="acgn-dl-slot"></div>'
            return status_md, payload, fallback_html
        except Exception as exc:
            self.logger.log("ERROR", f"BOOK_EXPORT_BROWSER | exc={exc.__class__.__name__}")
            return f"⚠️ 无法生成下载：{exc}", "", ""

    # ------------------------------------------------------------------
    # Tab 4: History Listing, Reload to Quick Refine, Delete & Clear
    # ------------------------------------------------------------------
    def get_history_table_and_choices(
        self,
    ) -> Tuple[List[List[str]], List[Tuple[str, str]], Optional[str]]:
        tasks: List[HistoryTaskSummary] = self.history_store.list_tasks(limit=100)
        rows: List[List[str]] = []
        choices: List[Tuple[str, str]] = []
        for t in tasks:
            rows.append(
                [
                    t.task_id,
                    t.updated_at,
                    t.source_type,
                    _preview_line(t.title, 28),
                    t.work_title,
                    t.model_tier,
                    t.naming_policy,
                    f"{t.completed_chunks}/{t.total_chunks} ({t.status})",
                    str(t.total_jp_chars),
                    f"{t.elapsed_sec:.1f}",
                    t.flags_summary,
                ]
            )
            choices.append(
                (f"[{t.updated_at}] {t.title} ({t.source_type}, {t.total_jp_chars}字)", t.task_id)
            )
        first_id = choices[0][1] if choices else None
        return rows, choices, first_id

    def reload_history_into_quick_session(
        self, task_id: str
    ) -> Tuple[
        str,
        str,
        str,
        str,
        List[List[str]],
        List[str],
        Optional[str],
        str,
        str,
        str,
        str,
        str,
        bool,
        bool,
    ]:
        detail = self.history_store.get_task_detail(task_id)
        if detail is None:
            raise ValueError("未找到指定的历史记录")

        chunk_results: List[ChunkTranslationResult] = []
        origins: List[Tuple[int, int, str]] = []
        for flat_idx, rec in enumerate(detail.chunks):
            cr = rec.to_chunk_result()
            cr.index = flat_idx
            chunk_results.append(cr)
            origins.append((rec.chapter_index, rec.chunk_index, rec.chapter_title))

        with self._lock:
            self.quick_session = QuickSessionState(
                history_task_id=detail.summary.task_id,
                work_id=detail.summary.work_id,
                work_title=detail.summary.work_title,
                naming_policy=detail.summary.naming_policy,
                mode=detail.summary.mode,
                normalize_quotes=detail.normalize_quotes,
                yuri_pronoun_alert=detail.yuri_pronoun_alert,
                extra_glossary_text=detail.extra_glossary_text,
                source_jp_text=detail.source_jp_text,
                chunks=chunk_results,
                chunk_origins=origins,
            )

        dd_choices = self.build_chunk_dropdown_choices(chunk_results)
        first_choice = dd_choices[0] if dd_choices else None
        sel_info, sel_jp, sel_zh = self.inspect_chunk_by_label(first_choice)
        banner = (
            f"📂 已从历史库回载《{detail.summary.title}》（共 `{len(chunk_results)}` 段，"
            f"记录 ID：`{detail.summary.task_id}`），可直接点选下方任意段落重翻或精修。"
        )
        mode_ui = (
            "serial（串行精翻）"
            if detail.summary.mode == "serial"
            else "parallel（极速并发）"
        )
        return (
            detail.source_jp_text,
            format_naming_policy_choice(detail.summary.naming_policy),
            detail.extra_glossary_text,
            detail.assembled_zh_text,
            self.build_bilingual_table_rows(chunk_results),
            dd_choices,
            first_choice,
            sel_info,
            sel_jp,
            sel_zh,
            banner,
            mode_ui,
            detail.normalize_quotes,
            detail.yuri_pronoun_alert,
        )


def build_gradio_app(controller: WorkbenchController) -> Any:
    """Construct the formal 5-Tab Gradio Blocks private translation workbench."""
    import gradio as gr

    init_works = controller.get_work_dropdown_choices()
    default_work_id = init_works[0][1] if init_works else "default"
    default_work: WorkProfile = (
        controller.glossary_store.get_work(default_work_id)
        or controller.glossary_store.ensure_default_work()
    )
    default_policy_ui = format_naming_policy_choice(default_work.naming_policy)
    ui_theme = _build_ui_theme(gr)

    blocks_kwargs: Dict[str, Any] = {
        "title": f"TaroColabTrans ({controller.infer_client.tier.tier_id})"
    }
    blocks_params = set(inspect.signature(gr.Blocks.__init__).parameters.keys())
    if "css" in blocks_params:
        blocks_kwargs["css"] = UI_CUSTOM_CSS
    if ui_theme is not None and "theme" in blocks_params:
        blocks_kwargs["theme"] = ui_theme

    with gr.Blocks(**blocks_kwargs) as demo:
        # True Fixed Sticky Word-Style Topbar + Always-Visible 34px Telemetry Bar
        with gr.Column(elem_classes=["acgn-sticky-header"]):
            with gr.Row(elem_classes=["acgn-ribbon-row"]):
                with gr.Column():
                    gr.Markdown(
                        f"**TaroColabTrans**　`{controller.infer_client.tier.tier_id} · {controller.infer_client.tier.parallel}并发`",
                        elem_classes=["acgn-brand-md"],
                    )
                with gr.Column():
                    global_work_dd = gr.Dropdown(
                        choices=init_works,
                        value=default_work_id,
                        show_label=False,
                        container=False,
                        elem_classes=["acgn-solid-dd"],
                    )
                with gr.Column(elem_classes=["acgn-incog-wrap"]):
                    incognito_chk = gr.Checkbox(
                        value=False,
                        label="⊘",
                        container=False,
                    )
                with gr.Column():
                    theme_toggle_btn = gr.Button(
                        "☾",
                        variant="secondary",
                        size="sm",
                        elem_id="acgn-theme-btn",
                        elem_classes=["acgn-icon-btn"],
                    )
                with gr.Column():
                    refresh_health_btn = gr.Button(
                        "↻ 刷新", variant="secondary", size="sm"
                    )

            health_bar_md = gr.Markdown(
                value=controller.health_monitor.format_status_bar(),
                elem_classes=["acgn-telemetry-strip"],
            )

        with gr.Tabs() as main_tabs:
            # ==================================================================
            # TAB 1: 快翻 & 双语精修（四类表面语义 + 展开不变形 + 柔光点窄列总览）
            # ==================================================================
            with gr.Tab("⚡ 快翻 & 双语精修", id="tab_quick"):
                with gr.Row(elem_classes=["acgn-quick-top"]):
                    # Pane 1: Writable Japanese Input (Surface ① #FFFFFF solid border)
                    with gr.Column(elem_classes=["acgn-pane-src"]):
                        char_counter_md = gr.Markdown(
                            value=controller.count_jp_chars_markdown(""),
                            elem_classes=["acgn-meta-line"],
                        )
                        jp_input_box = gr.Textbox(
                            label="1 · 日文原文（可编辑）",
                            placeholder="在此粘贴日文轻小说 / Pixiv / 百合同人正文...",
                            lines=14,
                            max_lines=14,
                            elem_classes=["acgn-write"],
                        )

                    # Pane 2: Read-Only Chinese Output (Surface ② #F2F4F8 soft dashed border)
                    with gr.Column(elem_classes=["acgn-pane-zh"]):
                        progress_md = gr.Markdown(
                            value="等待输入待翻译日文文本",
                            elem_classes=["acgn-meta-line"],
                        )
                        zh_output_box = gr.Textbox(
                            label="2 · 简体中文译文（只读预览）",
                            lines=14,
                            max_lines=14,
                            interactive=False,
                            elem_classes=["acgn-readonly"],
                        )

                    # Pane 3: Right Tool Rail (Surface ④ Shell #E6EAF0, hairline-separated sections)
                    with gr.Column(elem_classes=["acgn-rail"]):
                        with gr.Column(elem_classes=["acgn-rail-section"]):
                            with gr.Row(elem_classes=["acgn-rail-cta"]):
                                translate_btn = gr.Button(
                                    "🚀 开始翻译", variant="primary"
                                )
                                clear_btn = gr.Button(
                                    "清空", variant="secondary"
                                )
                        with gr.Column(elem_classes=["acgn-rail-section"]):
                            quick_policy_dd = gr.Dropdown(
                                choices=NAMING_POLICY_UI_CHOICES,
                                value=default_policy_ui,
                                label="命名与称谓策略",
                                elem_classes=["acgn-solid-dd"],
                            )
                        with gr.Column(elem_classes=["acgn-rail-section"]):
                            mode_radio = gr.Radio(
                                choices=["parallel（极速并发）", "serial（串行精翻）"],
                                value="parallel（极速并发）",
                                label=f"调度模式（{controller.default_chunk_chars} 字/段）",
                            )
                        with gr.Column(elem_classes=["acgn-rail-section"]):
                            norm_quote_chk = gr.Checkbox(
                                value=True, label="规范中文引号「」→“”"
                            )
                            yuri_alert_chk = gr.Checkbox(
                                value=True, label="百合同人“他”字误译告警"
                            )
                        with gr.Column(elem_classes=["acgn-rail-section"]):
                            with gr.Accordion("＋ 临时补充术语（高于作品库）", open=False):
                                with gr.Row(elem_classes=["acgn-scan-head"]):
                                    gr.Markdown("原文=译文=备注", elem_classes=["acgn-sec-title"])
                                    scan_names_btn = gr.Button(
                                        "🔍 扫描人名",
                                        variant="secondary",
                                        size="sm",
                                    )
                                scan_names_status_md = gr.Markdown(
                                    "",
                                    visible=False,
                                    elem_classes=["acgn-scan-status"],
                                )
                                extra_glossary_box = gr.Textbox(
                                    show_label=False,
                                    placeholder="先輩=学姐=临时覆盖\n高松燈=高松燈=原名锁定",
                                    lines=4,
                                    max_lines=6,
                                    elem_classes=["acgn-solid-input"],
                                )

                # Bottom Dock: 4-Col Narrow-Index/Time Table (5fr) + Clean Refinement Pane (7fr)
                with gr.Row(elem_classes=["acgn-quick-bottom"]):
                    with gr.Column(elem_classes=["acgn-pane-main"]):
                        bilingual_df = gr.Dataframe(
                            headers=["段号", "日文原文摘要", "中文译文摘要", "耗时"],
                            datatype=["html", "str", "str", "str"],
                            type="array",
                            value=[],
                            label="双语逐段总览",
                            interactive=False,
                            wrap=True,
                            elem_classes=["acgn-bi-table"],
                        )

                    with gr.Column(elem_classes=["acgn-pane-main"]):
                        with gr.Row(elem_classes=["acgn-refine-bar"]):
                            with gr.Column():
                                chunk_select_dd = gr.Dropdown(
                                    choices=[],
                                    value=None,
                                    show_label=False,
                                    container=False,
                                    elem_classes=["acgn-solid-dd"],
                                )
                            with gr.Column():
                                gr.Markdown(
                                    "逐段精修",
                                    elem_classes=["acgn-sec-title"],
                                )
                            save_manual_btn = gr.Button(
                                "💾 保存精修", variant="primary", size="sm"
                            )
                            retune_btn = gr.Button(
                                "🎯 独立重翻", variant="secondary", size="sm"
                            )
                        sel_chunk_info_md = gr.Markdown(value="", visible=False)

                        with gr.Row(elem_classes=["acgn-split-2"]):
                            with gr.Column():
                                sel_jp_box = gr.Textbox(
                                    label="该段日文原文（只读对照）",
                                    lines=7,
                                    max_lines=7,
                                    interactive=False,
                                    elem_classes=["acgn-readonly-sm"],
                                )
                            with gr.Column():
                                sel_zh_box = gr.Textbox(
                                    label="该段中文译文（可编辑保存）",
                                    lines=7,
                                    max_lines=7,
                                    interactive=True,
                                    elem_classes=["acgn-write-sm"],
                                )

                        with gr.Accordion("🎛️ 单段重翻采样参数与专属术语", open=False):
                            with gr.Row(elem_classes=["acgn-split-2"]):
                                with gr.Column():
                                    retune_temp_slider = gr.Slider(
                                        minimum=0.0,
                                        maximum=1.0,
                                        step=0.02,
                                        value=DECODE_BASELINE.temperature,
                                        label="Temperature",
                                    )
                                    retune_freq_slider = gr.Slider(
                                        minimum=0.0,
                                        maximum=1.0,
                                        step=0.02,
                                        value=DECODE_BASELINE.frequency_penalty,
                                        label="Frequency Penalty",
                                    )
                                with gr.Column():
                                    retune_extra_glossary_box = gr.Textbox(
                                        label="单段专属补充术语（原文=译文）",
                                        placeholder="お姉さま=お姉さま",
                                        lines=4,
                                        elem_classes=["acgn-solid-input"],
                                    )

            # ==================================================================
            # TAB 2: 整书异步翻译（左栏集中启动前配置 + 中进度 + 右统一译本导出）
            # ==================================================================
            with gr.Tab("📚 整书异步翻译", id="tab_book"):
                with gr.Row(elem_classes=["acgn-book-grid"]):
                    with gr.Column(elem_classes=["acgn-rail-left"]):
                        gr.Markdown("上传日文原书 (.txt / .epub)", elem_classes=["acgn-sec-title"])
                        book_file_input = gr.File(
                            show_label=False,
                            container=False,
                            file_types=[".txt", ".epub"],
                            elem_classes=["acgn-compact-upload"],
                        )
                        book_meta_md = gr.Markdown(
                            value="",
                            visible=False,
                            elem_classes=["acgn-meta-line", "acgn-meta-wrap"],
                        )
                        with gr.Row(elem_classes=["acgn-chap-head"]):
                            gr.Markdown("勾选待翻译章节", elem_classes=["acgn-sec-title"])
                            sel_all_chaps_btn = gr.Button(
                                "全选", variant="secondary", size="sm"
                            )
                            unsel_all_chaps_btn = gr.Button(
                                "清空", variant="secondary", size="sm"
                            )
                        chapter_cbg = gr.CheckboxGroup(
                            choices=[],
                            value=[],
                            show_label=False,
                            container=False,
                            elem_classes=["acgn-chapter-list"],
                        )
                        with gr.Accordion("⚙️ 整书翻译参数与临时术语", open=False):
                            book_policy_dd = gr.Dropdown(
                                choices=NAMING_POLICY_UI_CHOICES,
                                value=default_policy_ui,
                                label="命名与称谓策略",
                                elem_classes=["acgn-solid-dd"],
                            )
                            book_mode_radio = gr.Radio(
                                choices=["parallel（极速并发）", "serial（串行精翻）"],
                                value="parallel（极速并发）",
                                label="调度模式",
                            )
                            book_norm_quote_chk = gr.Checkbox(
                                value=True, label="规范中文引号「」→“”"
                            )
                            book_yuri_alert_chk = gr.Checkbox(
                                value=True, label="百合同人“他”字误译告警"
                            )
                            with gr.Row(elem_classes=["acgn-scan-head"]):
                                gr.Markdown("整书临时补充术语", elem_classes=["acgn-sec-title"])
                                book_scan_names_btn = gr.Button(
                                    "🔍 扫描人名",
                                    variant="secondary",
                                    size="sm",
                                )
                            book_scan_names_status_md = gr.Markdown(
                                "",
                                visible=False,
                                elem_classes=["acgn-scan-status"],
                            )
                            book_extra_glossary_box = gr.Textbox(
                                show_label=False,
                                placeholder="先輩=学姐=临时覆盖\n高松燈=高松燈=原名锁定",
                                lines=3,
                                elem_classes=["acgn-solid-input"],
                            )

                    with gr.Column(elem_classes=["acgn-pane-main"]):
                        with gr.Row(elem_classes=["acgn-toolbar-3"]):
                            start_book_btn = gr.Button(
                                "▶️ 启动整书翻译", variant="primary"
                            )
                            refresh_book_btn = gr.Button(
                                "🔄 刷新进度", variant="secondary"
                            )
                            cancel_book_btn = gr.Button(
                                "⏹️ 安全取消", variant="stop"
                            )
                        book_progress_md = gr.Markdown(
                            value=controller.book_runner.get_snapshot().format_markdown(),
                            elem_classes=["acgn-meta-line", "acgn-meta-wrap"],
                        )

                    with gr.Column(elem_classes=["acgn-rail"]):
                        with gr.Column(elem_classes=["acgn-rail-section"]):
                            gr.Markdown("📥 译本导出（每章完成即时可导）", elem_classes=["acgn-sec-title"])
                            book_export_fmt_radio = gr.Radio(
                                choices=BOOK_EXPORT_FORMAT_CHOICES,
                                value="zh_epub",
                                label="导出格式",
                            )
                        with gr.Column(elem_classes=["acgn-rail-section"]):
                            book_export_channel_radio = gr.Radio(
                                choices=BOOK_EXPORT_CHANNEL_CHOICES,
                                value="browser",
                                label="保存方式",
                            )
                        with gr.Column(elem_classes=["acgn-rail-section"]):
                            exp_unified_btn = gr.Button(
                                "⬇️ 导出译本",
                                variant="primary",
                            )
                            book_export_status_md = gr.Markdown(
                                value="",
                                elem_classes=["acgn-meta-line", "acgn-meta-wrap"],
                            )
                            book_dl_fallback_html = gr.HTML(value="")
                            book_dl_payload_box = gr.Textbox(
                                value="",
                                interactive=False,
                                show_label=False,
                                container=False,
                                elem_classes=["acgn-hidden-bridge"],
                            )

            # ==================================================================
            # TAB 3: 作品术语库（左全宽表格 + 右 310px 快速增删与原名锁定栏）
            # ==================================================================
            with gr.Tab("📖 作品术语库", id="tab_glossary"):
                with gr.Row(elem_classes=["acgn-glossary-grid"]):
                    with gr.Column(elem_classes=["acgn-pane-main"]):
                        glossary_feedback_md = gr.Markdown(
                            value=f"当前作品：**{default_work.title}**（持久化位置：`{controller.storage_desc}`）",
                            elem_classes=["acgn-meta-line"],
                        )
                        work_entries_df = gr.Dataframe(
                            headers=["原文", "译文", "备注"],
                            datatype=["str", "str", "str"],
                            col_count=(3, "fixed"),
                            row_count=(1, "dynamic"),
                            type="array",
                            value=controller.get_work_entries_rows(default_work_id) or [["", "", ""]],
                            label="作品专属术语表（双击单元格可直接输入编辑，点击保存生效）",
                            interactive=True,
                            elem_classes=["acgn-glossary-table"],
                        )
                        save_df_btn = gr.Button("💾 保存表格修改", variant="primary", size="sm")

                        with gr.Accordion("🗂️ 作品管理与默认命名策略", open=False):
                            gr.Markdown("新建或删除当前作品", elem_classes=["acgn-sec-title"])
                            with gr.Row(elem_classes=["acgn-inline-bar"]):
                                with gr.Column():
                                    new_work_title_box = gr.Textbox(
                                        show_label=False,
                                        container=False,
                                        placeholder="输入新建作品名称（如：BanG Dream! It's MyGO!!!!!）",
                                        elem_classes=["acgn-solid-input"],
                                    )
                                create_work_btn = gr.Button("＋ 新建并切换", variant="primary")
                                delete_work_btn = gr.Button("🗑️ 删除当前", variant="stop")

                            gr.Markdown("该作品默认记忆的命名策略", elem_classes=["acgn-sec-title"])
                            with gr.Row(elem_classes=["acgn-inline-bar-2"]):
                                with gr.Column():
                                    work_default_policy_dd = gr.Dropdown(
                                        choices=NAMING_POLICY_UI_CHOICES,
                                        value=default_policy_ui,
                                        show_label=False,
                                        container=False,
                                        elem_classes=["acgn-solid-dd"],
                                    )
                                save_work_policy_btn = gr.Button(
                                    "💾 保存策略", variant="secondary"
                                )

                        with gr.Accordion("📦 批量文本导入 / 导出（原文=译文=备注）", open=False):
                            batch_text_box = gr.Textbox(
                                label="术语表纯文本",
                                lines=5,
                                elem_classes=["acgn-solid-input"],
                            )
                            with gr.Row(elem_classes=["acgn-toolbar-3"]):
                                export_work_txt_btn = gr.Button("📤 导出至文本框", variant="secondary", size="sm")
                                import_merge_btn = gr.Button("📥 合并导入", variant="primary", size="sm")
                                import_replace_btn = gr.Button("📥 覆盖导入", variant="stop", size="sm")

                    with gr.Column(elem_classes=["acgn-rail"]):
                        with gr.Column(elem_classes=["acgn-rail-section", "acgn-compact-form"]):
                            gr.Markdown("＋ 单条快速增删", elem_classes=["acgn-sec-title"])
                            entry_src_box = gr.Textbox(label="日文原文", placeholder="千早愛音", elem_classes=["acgn-solid-input"])
                            entry_dst_box = gr.Textbox(label="目标译文 / 原名锁定", placeholder="千早愛音", elem_classes=["acgn-solid-input"])
                            entry_note_box = gr.Textbox(label="备注（可选）", placeholder="女性角色原名", elem_classes=["acgn-solid-input"])
                            with gr.Row(elem_classes=["acgn-split-2"]):
                                upsert_entry_btn = gr.Button("＋ 添加/更新", variant="primary", size="sm")
                                delete_entry_btn = gr.Button("－ 按原文删", variant="secondary", size="sm")

                        with gr.Column(elem_classes=["acgn-rail-section"]):
                            gr.Markdown("🔒 一键日文原名锁定", elem_classes=["acgn-sec-title"])
                            jp_lock_paste_box = gr.Textbox(
                                label="粘贴角色名（每行一个或顿号分隔）",
                                placeholder="高松燈\n千早愛音\n要楽奈\n長崎そよ\n椎名立希",
                                lines=5,
                                elem_classes=["acgn-solid-input"],
                            )
                            overwrite_locks_chk = gr.Checkbox(
                                value=False,
                                label="覆盖已有手动译名",
                            )
                            add_locks_btn = gr.Button(
                                "🔒 批量生成 原名=原名", variant="primary", size="sm"
                            )

            # ==================================================================
            # TAB 4: 历史记录（像素对齐顶栏 + 全宽列表）
            # ==================================================================
            with gr.Tab("🗂️ 历史记录", id="tab_history"):
                init_hist_rows, init_hist_choices, init_hist_id = (
                    controller.get_history_table_and_choices()
                )
                with gr.Column(elem_classes=["acgn-pane-main"]):
                    history_feedback_md = gr.Markdown(
                        value="可查看历史快翻与整书记录、一键回载至精修台，或物理擦除历史数据。",
                        elem_classes=["acgn-meta-line"],
                    )
                    gr.Markdown("选择历史记录", elem_classes=["acgn-sec-title"])
                    with gr.Row(elem_classes=["acgn-inline-bar"]):
                        with gr.Column():
                            hist_select_dd = gr.Dropdown(
                                choices=init_hist_choices,
                                value=init_hist_id,
                                show_label=False,
                                container=False,
                                elem_classes=["acgn-solid-dd"],
                            )
                        reload_hist_btn = gr.Button(
                            "📂 回载至快翻精修", variant="primary"
                        )
                        delete_hist_btn = gr.Button(
                            "🗑️ 删除选中", variant="stop"
                        )
                    history_df = gr.Dataframe(
                        headers=[
                            "任务ID",
                            "更新时间",
                            "类型",
                            "标题",
                            "所属作品",
                            "模型档位",
                            "命名策略",
                            "完成段数",
                            "原文字符",
                            "耗时(s)",
                            "质检摘要",
                        ],
                        type="array",
                        value=init_hist_rows,
                        interactive=False,
                        label="历史翻译任务列表",
                    )
                    with gr.Row(elem_classes=["acgn-split-2"]):
                        refresh_hist_btn = gr.Button("🔄 刷新历史列表", variant="secondary", size="sm")
                        clear_all_hist_btn = gr.Button(
                            "⚠️ 一键清空全部历史（SQLite VACUUM 物理擦除）",
                            variant="stop",
                            size="sm",
                        )

            # ==================================================================
            # TAB 5: 运行健康与日志（全宽概览 + 对称双栏只读日志）
            # ==================================================================
            with gr.Tab("🩺 运行健康与日志", id="tab_health"):
                with gr.Column(elem_classes=["acgn-pane-main"]):
                    runtime_overview_md = gr.Markdown(
                        value=controller.format_runtime_overview(incognito=False),
                        elem_classes=["acgn-meta-line", "acgn-meta-wrap"],
                    )
                    with gr.Row(elem_classes=["acgn-split-2"]):
                        with gr.Column():
                            refresh_logs_btn = gr.Button(
                                "↻ 刷新结构化事件日志", variant="secondary", size="sm"
                            )
                            app_log_box = gr.Textbox(
                                label="应用运行事件日志（只读 · 零正文隐私保护）",
                                value=controller.logger.dump_text(),
                                lines=15,
                                max_lines=15,
                                interactive=False,
                                elem_classes=["acgn-mono"],
                            )
                        with gr.Column():
                            refresh_raw_llama_btn = gr.Button(
                                "↻ 刷新 llama-server 原始日志尾部", variant="secondary", size="sm"
                            )
                            raw_llama_log_box = gr.Textbox(
                                label="llama-server stdout/stderr（只读 · 最近 80 行）",
                                value=controller.health_monitor.read_llama_raw_tail(max_lines=80),
                                lines=15,
                                max_lines=15,
                                interactive=False,
                                elem_classes=["acgn-mono"],
                            )

        gr.Markdown(
            "© 2026 TaroColabTrans · Co-crafted by Taro & Antigravity · Powered by Google Colab",
            elem_classes=["acgn-footer"],
        )

        # ======================================================================
        # Event Wiring (User-initiated `.input` avoids programmatic `.change` cascades)
        # ======================================================================
        def _sync_work_selection(work_id: str):
            p = controller.glossary_store.get_work(work_id) or controller.glossary_store.ensure_default_work()
            pol_ui = format_naming_policy_choice(p.naming_policy)
            rows = controller.get_work_entries_rows(p.work_id) or [["", "", ""]]
            msg = f"当前编辑作品：**{p.title}**（共 `{len(p.entries)}` 条术语 ｜ 默认策略：`{p.naming_policy}`）"
            return pol_ui, pol_ui, pol_ui, rows, msg

        work_user_event = getattr(global_work_dd, "input", global_work_dd.change)
        work_user_event(
            fn=_sync_work_selection,
            inputs=[global_work_dd],
            outputs=[
                quick_policy_dd,
                book_policy_dd,
                work_default_policy_dd,
                work_entries_df,
                glossary_feedback_md,
            ],
            queue=False,
        )

        incognito_chk.change(
            fn=controller.format_runtime_overview,
            inputs=[incognito_chk],
            outputs=[runtime_overview_md],
            queue=False,
        )

        def _refresh_global_status(incog: bool, force_refresh: bool = False):
            return (
                controller.health_monitor.format_status_bar(force_refresh=force_refresh),
                controller.logger.dump_text(),
                controller.format_runtime_overview(bool(incog)),
            )

        refresh_health_btn.click(
            fn=lambda incog: _refresh_global_status(incog, force_refresh=True),
            inputs=[incognito_chk],
            outputs=[health_bar_md, app_log_box, runtime_overview_md],
            queue=False,
        )
        refresh_logs_btn.click(
            fn=_refresh_global_status,
            inputs=[incognito_chk],
            outputs=[health_bar_md, app_log_box, runtime_overview_md],
            queue=False,
        )
        refresh_raw_llama_btn.click(
            fn=lambda: controller.health_monitor.read_llama_raw_tail(80),
            inputs=[],
            outputs=[raw_llama_log_box],
            queue=False,
        )

        # --- Tab 1 Events ---
        jp_input_box.change(
            fn=controller.count_jp_chars_markdown,
            inputs=[jp_input_box],
            outputs=[char_counter_md],
            show_progress="hidden",
            queue=False,
        )

        def _ui_scan_quick_names(jp_txt: str, work_id: str, extra_g: str):
            merged, status_msg = controller.scan_candidate_names_for_text(
                jp_txt, work_id, extra_g
            )
            return merged, gr.update(value=status_msg, visible=bool(status_msg))

        scan_names_btn.click(
            fn=_ui_scan_quick_names,
            inputs=[jp_input_box, global_work_dd, extra_glossary_box],
            outputs=[extra_glossary_box, scan_names_status_md],
            show_progress="hidden",
            queue=False,
        )

        def _clear_quick_panel():
            return (
                "",
                controller.count_jp_chars_markdown(""),
                "等待输入待翻译日文文本",
                "",
                [],
                gr.update(choices=[], value=None),
                "尚未选择分段",
                "",
                "",
            )

        clear_btn.click(
            fn=_clear_quick_panel,
            inputs=[],
            outputs=[
                jp_input_box,
                char_counter_md,
                progress_md,
                zh_output_box,
                bilingual_df,
                chunk_select_dd,
                sel_chunk_info_md,
                sel_jp_box,
                sel_zh_box,
            ],
            queue=False,
        )

        async def _ui_stream_quick(
            jp_txt: str,
            w_id: str,
            pol_ui: str,
            extra_g: str,
            m_choice: str,
            n_quote: bool,
            y_alert: bool,
            incog: bool,
        ):
            try:
                last_zh_snapshot: Optional[str] = None
                last_zh_push_mono: float = 0.0
                min_zh_push_interval_sec: float = 1.2
                async for (
                    banner,
                    zh_txt,
                    t_rows,
                    dd_list,
                    dd_val,
                    s_info,
                    s_jp,
                    s_zh,
                    log_txt,
                    h_bar,
                ) in controller.stream_quick_translate(
                    jp_text=jp_txt,
                    work_id=w_id,
                    naming_policy_choice=pol_ui,
                    extra_glossary_text=extra_g,
                    mode_choice=m_choice,
                    normalize_quotes=n_quote,
                    yuri_pronoun_alert=y_alert,
                    incognito=incog,
                ):
                    is_final = bool(dd_list)
                    if is_final:
                        last_zh_snapshot = zh_txt
                        yield (
                            banner,
                            zh_txt,
                            t_rows,
                            gr.update(choices=dd_list, value=dd_val),
                            s_info,
                            s_jp,
                            s_zh,
                            log_txt,
                            h_bar,
                        )
                        continue

                    now_mono = time.monotonic()
                    zh_changed = zh_txt != last_zh_snapshot
                    should_push_zh = zh_changed and (
                        last_zh_push_mono <= 0.0
                        or (now_mono - last_zh_push_mono) >= min_zh_push_interval_sec
                    )
                    if should_push_zh:
                        last_zh_snapshot = zh_txt
                        last_zh_push_mono = now_mono
                        # Mid-stream: push only banner + throttled zh_txt; skip heavy Dataframe/log DOM repaints
                        yield (
                            banner,
                            zh_txt,
                            gr.update(),
                            gr.update(),
                            gr.update(),
                            gr.update(),
                            gr.update(),
                            gr.update(),
                            gr.update(),
                        )
                    else:
                        # Lightweight heartbeat tick: update ONLY progress banner to avoid UI/proxy lag
                        yield (
                            banner,
                            gr.update(),
                            gr.update(),
                            gr.update(),
                            gr.update(),
                            gr.update(),
                            gr.update(),
                            gr.update(),
                            gr.update(),
                        )
            except Exception as exc:
                # Privacy redline: log only exception class name to app_events.log
                controller.logger.log("ERROR", f"快翻流程异常: {exc.__class__.__name__}")
                yield (
                    f"❌ 翻译异常中断：{exc}",
                    "",
                    [],
                    gr.update(choices=[], value=None),
                    "翻译异常中断",
                    "",
                    "",
                    controller.logger.dump_text(),
                    controller.health_monitor.format_status_bar(),
                )

        translate_btn.click(
            fn=_ui_stream_quick,
            inputs=[
                jp_input_box,
                global_work_dd,
                quick_policy_dd,
                extra_glossary_box,
                mode_radio,
                norm_quote_chk,
                yuri_alert_chk,
                incognito_chk,
            ],
            outputs=[
                progress_md,
                zh_output_box,
                bilingual_df,
                chunk_select_dd,
                sel_chunk_info_md,
                sel_jp_box,
                sel_zh_box,
                app_log_box,
                health_bar_md,
            ],
        )

        chunk_user_event = getattr(chunk_select_dd, "input", chunk_select_dd.change)
        chunk_user_event(
            fn=controller.inspect_chunk_by_label,
            inputs=[chunk_select_dd],
            outputs=[sel_chunk_info_md, sel_jp_box, sel_zh_box],
            queue=False,
        )

        def _on_bilingual_row_select(evt: Any, current_rows: Any):
            label = ""
            row_val = getattr(evt, "row_value", None)
            if isinstance(row_val, (list, tuple)) and row_val:
                m = re.search(r"#\d+", str(row_val[0] or ""))
                if m:
                    label = m.group(0)
            if not label:
                row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else int(evt.index)
                rows_list = list(current_rows or [])
                if 0 <= int(row_idx) < len(rows_list) and rows_list[int(row_idx)]:
                    m = re.search(r"#\d+", str(rows_list[int(row_idx)][0] or ""))
                    if m:
                        label = m.group(0)
                if not label:
                    label = f"#{int(row_idx) + 1}"
            info, jp_s, zh_s = controller.inspect_chunk_by_label(label)
            return label, info, jp_s, zh_s

        # Resolve `gr.SelectData` at runtime so `from __future__ import annotations`
        # never triggers `NameError: name 'gr' is not defined` inside Gradio 5 `get_type_hints()`.
        _on_bilingual_row_select.__annotations__ = {
            "evt": gr.SelectData,
            "current_rows": Any,
        }

        bilingual_df.select(
            fn=_on_bilingual_row_select,
            inputs=[bilingual_df],
            outputs=[chunk_select_dd, sel_chunk_info_md, sel_jp_box, sel_zh_box],
            queue=False,
        )

        async def _ui_retune_chunk(
            c_label: Optional[str],
            temp: float,
            freq: float,
            extra_g: str,
            pol_ui: str,
            n_quote: bool,
            y_alert: bool,
            incog: bool,
        ):
            try:
                return await controller.retune_selected_chunk(
                    chunk_label=c_label,
                    temperature=temp,
                    frequency_penalty=freq,
                    single_extra_glossary=extra_g,
                    naming_policy_choice=pol_ui,
                    normalize_quotes=n_quote,
                    yuri_pronoun_alert=y_alert,
                    incognito=incog,
                )
            except Exception as exc:
                return (
                    gr.update(),
                    gr.update(),
                    f"❌ 单段重翻失败：{exc}",
                    gr.update(),
                    controller.logger.dump_text(),
                    controller.health_monitor.format_status_bar(),
                )

        retune_btn.click(
            fn=_ui_retune_chunk,
            inputs=[
                chunk_select_dd,
                retune_temp_slider,
                retune_freq_slider,
                retune_extra_glossary_box,
                quick_policy_dd,
                norm_quote_chk,
                yuri_alert_chk,
                incognito_chk,
            ],
            outputs=[
                zh_output_box,
                bilingual_df,
                sel_chunk_info_md,
                sel_zh_box,
                app_log_box,
                health_bar_md,
            ],
        )

        def _ui_save_manual(
            c_label: Optional[str],
            ed_zh: str,
            pol_ui: str,
            n_quote: bool,
            y_alert: bool,
            incog: bool,
            extra_g: str,
        ):
            try:
                return controller.save_manual_chunk_edit(
                    chunk_label=c_label,
                    edited_zh_text=ed_zh,
                    naming_policy_choice=pol_ui,
                    normalize_quotes=n_quote,
                    yuri_pronoun_alert=y_alert,
                    incognito=incog,
                    single_extra_glossary=extra_g,
                )
            except Exception as exc:
                return gr.update(), gr.update(), f"❌ 保存失败：{exc}", gr.update()

        save_manual_btn.click(
            fn=_ui_save_manual,
            inputs=[
                chunk_select_dd,
                sel_zh_box,
                quick_policy_dd,
                norm_quote_chk,
                yuri_alert_chk,
                incognito_chk,
                retune_extra_glossary_box,
            ],
            outputs=[zh_output_box, bilingual_df, sel_chunk_info_md, sel_zh_box],
            queue=False,
        )

        def _ui_scan_book_names(
            f_obj: Any, sel_chaps: Optional[Sequence[str]], work_id: str, extra_g: str
        ):
            merged, status_msg = controller.scan_candidate_names_for_book(
                f_obj, sel_chaps, work_id, extra_g
            )
            return merged, gr.update(value=status_msg, visible=bool(status_msg))

        book_scan_names_btn.click(
            fn=_ui_scan_book_names,
            inputs=[book_file_input, chapter_cbg, global_work_dd, book_extra_glossary_box],
            outputs=[book_extra_glossary_box, book_scan_names_status_md],
            show_progress="hidden",
            queue=False,
        )

        # --- Tab 2 Events ---
        def _on_book_upload(f_obj: Any):
            try:
                meta, choices, selected = controller.handle_book_upload(f_obj)
                return (
                    gr.update(value=meta, visible=bool(meta)),
                    gr.update(choices=choices, value=selected),
                    controller.book_runner.get_snapshot().format_markdown(),
                )
            except Exception as exc:
                return (
                    gr.update(value=f"❌ 解析书籍失败：{exc}", visible=True),
                    gr.update(choices=[], value=[]),
                    "",
                )

        book_file_input.change(
            fn=_on_book_upload,
            inputs=[book_file_input],
            outputs=[book_meta_md, chapter_cbg, book_progress_md],
            queue=False,
        )

        def _select_all_chapters():
            b = controller.book_runner.get_loaded_book()
            if not b:
                return gr.update(value=[])
            return gr.update(value=[str(c.chapter_index) for c in b.chapters])

        sel_all_chaps_btn.click(
            fn=_select_all_chapters, inputs=[], outputs=[chapter_cbg], queue=False
        )
        unsel_all_chaps_btn.click(
            fn=lambda: gr.update(value=[]), inputs=[], outputs=[chapter_cbg], queue=False
        )

        async def _ui_start_and_observe_book(
            sel_chaps: List[str],
            w_id: str,
            pol_ui: str,
            m_choice: str,
            extra_g: str,
            n_quote: bool,
            y_alert: bool,
            incog: bool,
        ):
            try:
                initial_md = controller.start_book_background_job(
                    selected_indices=sel_chaps,
                    work_id=w_id,
                    naming_policy_choice=pol_ui,
                    mode_choice=m_choice,
                    extra_glossary_text=extra_g,
                    normalize_quotes=n_quote,
                    yuri_pronoun_alert=y_alert,
                    incognito=incog,
                )
                yield initial_md, controller.logger.dump_text(), controller.health_monitor.format_status_bar()
                last_book_md = initial_md
                while controller.book_runner.is_running:
                    await asyncio.sleep(2.0)
                    snap = controller.book_runner.get_snapshot()
                    cur_md = snap.format_markdown()
                    if cur_md != last_book_md:
                        last_book_md = cur_md
                        yield (
                            cur_md,
                            gr.update(),
                            gr.update(),
                        )
                final_snap = controller.book_runner.get_snapshot()
                yield (
                    final_snap.format_markdown(),
                    controller.logger.dump_text(),
                    controller.health_monitor.format_status_bar(),
                )
            except Exception as exc:
                yield (
                    f"❌ 启动整书翻译失败：{exc}",
                    controller.logger.dump_text(),
                    controller.health_monitor.format_status_bar(),
                )

        start_book_btn.click(
            fn=_ui_start_and_observe_book,
            inputs=[
                chapter_cbg,
                global_work_dd,
                book_policy_dd,
                book_mode_radio,
                book_extra_glossary_box,
                book_norm_quote_chk,
                book_yuri_alert_chk,
                incognito_chk,
            ],
            outputs=[book_progress_md, app_log_box, health_bar_md],
        )

        refresh_book_btn.click(
            fn=lambda: (
                controller.book_runner.get_snapshot().format_markdown(),
                controller.logger.dump_text(),
                controller.health_monitor.format_status_bar(),
            ),
            inputs=[],
            outputs=[book_progress_md, app_log_box, health_bar_md],
            queue=False,
        )

        cancel_book_btn.click(
            fn=lambda: controller.book_runner.cancel().format_markdown(),
            inputs=[],
            outputs=[book_progress_md],
            queue=False,
        )

        exp_unified_evt = exp_unified_btn.click(
            fn=controller.export_book_unified,
            inputs=[book_export_fmt_radio, book_export_channel_radio, incognito_chk],
            outputs=[book_export_status_md, book_dl_payload_box, book_dl_fallback_html],
            queue=False,
        )
        then_params = set(inspect.signature(exp_unified_evt.then).parameters.keys())
        then_kwargs: Dict[str, Any] = {
            "fn": None,
            "inputs": [book_dl_payload_box],
            "outputs": [],
        }
        if "js" in then_params:
            then_kwargs["js"] = _BROWSER_BLOB_DOWNLOAD_JS
        elif "_js" in then_params:
            then_kwargs["_js"] = _BROWSER_BLOB_DOWNLOAD_JS
        if "queue" in then_params:
            then_kwargs["queue"] = False
        exp_unified_evt.then(**then_kwargs)

        # --- Tab 3: Work Glossary Events ---
        def _refresh_work_ui(active_id: str, msg_prefix: str = ""):
            choices = controller.get_work_dropdown_choices()
            valid_ids = {cid for _, cid in choices}
            chosen_id = active_id if active_id in valid_ids else choices[0][1]
            p = (
                controller.glossary_store.get_work(chosen_id)
                or controller.glossary_store.ensure_default_work()
            )
            pol_ui = format_naming_policy_choice(p.naming_policy)
            rows = controller.get_work_entries_rows(p.work_id) or [["", "", ""]]
            status = (
                f"{msg_prefix} ｜ 当前作品：**{p.title}**（共 `{len(p.entries)}` 条术语）"
                if msg_prefix
                else f"当前作品：**{p.title}**（共 `{len(p.entries)}` 条术语）"
            )
            return (
                gr.update(choices=choices, value=chosen_id),
                pol_ui,
                pol_ui,
                pol_ui,
                rows,
                status,
            )

        def _on_create_work(title: str, pol_ui: str, cur_id: str):
            try:
                created = controller.glossary_store.create_work(title, pol_ui)
                return ("", *_refresh_work_ui(created.work_id, f"✅ 已新建作品「{created.title}」"))
            except Exception as exc:
                return (title, *_refresh_work_ui(cur_id, f"⚠️ {exc}"))

        create_work_btn.click(
            fn=_on_create_work,
            inputs=[new_work_title_box, work_default_policy_dd, global_work_dd],
            outputs=[
                new_work_title_box,
                global_work_dd,
                quick_policy_dd,
                book_policy_dd,
                work_default_policy_dd,
                work_entries_df,
                glossary_feedback_md,
            ],
            queue=False,
        )

        def _on_delete_work(cur_id: str):
            controller.glossary_store.delete_work(cur_id)
            remaining = controller.glossary_store.list_works()
            next_id = remaining[0].work_id
            return _refresh_work_ui(next_id, "🗑️ 已删除原作品并切换至默认作品")

        delete_work_btn.click(
            fn=_on_delete_work,
            inputs=[global_work_dd],
            outputs=[
                global_work_dd,
                quick_policy_dd,
                book_policy_dd,
                work_default_policy_dd,
                work_entries_df,
                glossary_feedback_md,
            ],
            queue=False,
        )

        def _on_save_work_policy(cur_id: str, pol_ui: str):
            controller.glossary_store.update_naming_policy(cur_id, pol_ui)
            return _refresh_work_ui(cur_id, "💾 已更新作品默认命名策略")

        save_work_policy_btn.click(
            fn=_on_save_work_policy,
            inputs=[global_work_dd, work_default_policy_dd],
            outputs=[
                global_work_dd,
                quick_policy_dd,
                book_policy_dd,
                work_default_policy_dd,
                work_entries_df,
                glossary_feedback_md,
            ],
            queue=False,
        )

        def _on_save_df(cur_id: str, df_data: Any):
            rows = df_data.values.tolist() if hasattr(df_data, "values") else list(df_data or [])
            controller.glossary_store.replace_entries_from_rows(cur_id, rows)
            return _refresh_work_ui(cur_id, "💾 已保存表格术语修改")

        save_df_btn.click(
            fn=_on_save_df,
            inputs=[global_work_dd, work_entries_df],
            outputs=[
                global_work_dd,
                quick_policy_dd,
                book_policy_dd,
                work_default_policy_dd,
                work_entries_df,
                glossary_feedback_md,
            ],
            queue=False,
        )

        def _on_upsert_entry(cur_id: str, src: str, dst: str, note: str):
            try:
                controller.glossary_store.upsert_entry(cur_id, src, dst, note)
                return ("", "", "", *_refresh_work_ui(cur_id, f"✅ 已保存词条 `{src.strip()}`"))
            except Exception as exc:
                return (src, dst, note, *_refresh_work_ui(cur_id, f"⚠️ {exc}"))

        upsert_entry_btn.click(
            fn=_on_upsert_entry,
            inputs=[global_work_dd, entry_src_box, entry_dst_box, entry_note_box],
            outputs=[
                entry_src_box,
                entry_dst_box,
                entry_note_box,
                global_work_dd,
                quick_policy_dd,
                book_policy_dd,
                work_default_policy_dd,
                work_entries_df,
                glossary_feedback_md,
            ],
            queue=False,
        )

        def _on_delete_entry(cur_id: str, src: str):
            controller.glossary_store.delete_entry(cur_id, src)
            return ("", *_refresh_work_ui(cur_id, f"➖ 已移除词条 `{src.strip()}`"))

        delete_entry_btn.click(
            fn=_on_delete_entry,
            inputs=[global_work_dd, entry_src_box],
            outputs=[
                entry_src_box,
                global_work_dd,
                quick_policy_dd,
                book_policy_dd,
                work_default_policy_dd,
                work_entries_df,
                glossary_feedback_md,
            ],
            queue=False,
        )

        def _on_add_jp_locks(cur_id: str, names_txt: str, overwrite: bool):
            _, added, skipped = controller.glossary_store.add_jp_name_locks(
                cur_id, names_txt, overwrite_existing=bool(overwrite)
            )
            msg = f"🔒 已批量锁定日文原名 `{added}` 条" + (
                f"（跳过已有手动译名 `{skipped}` 条）" if skipped else ""
            )
            return ("", *_refresh_work_ui(cur_id, msg))

        add_locks_btn.click(
            fn=_on_add_jp_locks,
            inputs=[global_work_dd, jp_lock_paste_box, overwrite_locks_chk],
            outputs=[
                jp_lock_paste_box,
                global_work_dd,
                quick_policy_dd,
                book_policy_dd,
                work_default_policy_dd,
                work_entries_df,
                glossary_feedback_md,
            ],
            queue=False,
        )

        export_work_txt_btn.click(
            fn=controller.glossary_store.export_glossary_text,
            inputs=[global_work_dd],
            outputs=[batch_text_box],
            queue=False,
        )

        def _on_batch_import(cur_id: str, raw_txt: str, merge: bool):
            _, count = controller.glossary_store.import_glossary_text(cur_id, raw_txt, merge=merge)
            mode_str = "合并导入" if merge else "覆盖导入"
            return _refresh_work_ui(cur_id, f"📥 已{mode_str} `{count}` 条术语")

        import_merge_btn.click(
            fn=lambda cid, txt: _on_batch_import(cid, txt, True),
            inputs=[global_work_dd, batch_text_box],
            outputs=[
                global_work_dd,
                quick_policy_dd,
                book_policy_dd,
                work_default_policy_dd,
                work_entries_df,
                glossary_feedback_md,
            ],
            queue=False,
        )
        import_replace_btn.click(
            fn=lambda cid, txt: _on_batch_import(cid, txt, False),
            inputs=[global_work_dd, batch_text_box],
            outputs=[
                global_work_dd,
                quick_policy_dd,
                book_policy_dd,
                work_default_policy_dd,
                work_entries_df,
                glossary_feedback_md,
            ],
            queue=False,
        )

        # --- Tab 4: History Events ---
        def _refresh_history_ui(msg: str = "✅ 历史记录已刷新"):
            rows, choices, first_id = controller.get_history_table_and_choices()
            return msg, rows, gr.update(choices=choices, value=first_id)

        refresh_hist_btn.click(
            fn=lambda: _refresh_history_ui("✅ 历史记录列表已更新"),
            inputs=[],
            outputs=[history_feedback_md, history_df, hist_select_dd],
            queue=False,
        )

        def _on_delete_single_hist(task_id: Optional[str]):
            if not task_id:
                return _refresh_history_ui("⚠️ 请先选择一条要删除的历史记录")
            ok = controller.history_store.delete_task(task_id)
            msg = f"🗑️ 已删除记录 `{task_id}` 并完成物理页压缩" if ok else "⚠️ 未找到该记录"
            return _refresh_history_ui(msg)

        delete_hist_btn.click(
            fn=_on_delete_single_hist,
            inputs=[hist_select_dd],
            outputs=[history_feedback_md, history_df, hist_select_dd],
            queue=False,
        )

        def _on_clear_all_hist():
            removed = controller.history_store.clear_all_tasks()
            return _refresh_history_ui(
                f"🧹 已彻底清空全部 `{removed}` 条历史记录并执行 SQLite VACUUM 物理擦除"
            )

        clear_all_hist_btn.click(
            fn=_on_clear_all_hist,
            inputs=[],
            outputs=[history_feedback_md, history_df, hist_select_dd],
            queue=False,
        )

        def _on_reload_hist(task_id: Optional[str]):
            noop_updates = tuple(gr.update() for _ in range(14))
            if not task_id:
                return ("⚠️ 请先选择一条历史记录", *noop_updates)
            try:
                (
                    src_jp,
                    pol_ui,
                    extra_g,
                    zh_txt,
                    t_rows,
                    dd_list,
                    dd_val,
                    s_info,
                    s_jp,
                    s_zh,
                    banner,
                    mode_ui,
                    n_quote,
                    y_alert,
                ) = controller.reload_history_into_quick_session(task_id)
                return (
                    f"📂 已回载记录 `{task_id}` 并自动跳转至「⚡ 快翻 & 双语逐段精修」标签页",
                    gr.Tabs(selected="tab_quick"),
                    banner,
                    src_jp,
                    pol_ui,
                    mode_ui,
                    n_quote,
                    y_alert,
                    extra_g,
                    zh_txt,
                    t_rows,
                    gr.update(choices=dd_list, value=dd_val),
                    s_info,
                    s_jp,
                    s_zh,
                )
            except Exception as exc:
                return (f"❌ 回载失败：{exc}", *noop_updates)

        reload_hist_btn.click(
            fn=_on_reload_hist,
            inputs=[hist_select_dd],
            outputs=[
                history_feedback_md,
                main_tabs,
                progress_md,
                jp_input_box,
                quick_policy_dd,
                mode_radio,
                norm_quote_chk,
                yuri_alert_chk,
                extra_glossary_box,
                zh_output_box,
                bilingual_df,
                chunk_select_dd,
                sel_chunk_info_md,
                sel_jp_box,
                sel_zh_box,
            ],
            queue=False,
        )

        theme_click_params = set(inspect.signature(theme_toggle_btn.click).parameters.keys())
        theme_click_kwargs: Dict[str, Any] = {"fn": None, "inputs": [], "outputs": []}
        if "js" in theme_click_params:
            theme_click_kwargs["js"] = _TOGGLE_THEME_JS
        elif "_js" in theme_click_params:
            theme_click_kwargs["_js"] = _TOGGLE_THEME_JS
        if "queue" in theme_click_params:
            theme_click_kwargs["queue"] = False
        theme_toggle_btn.click(**theme_click_kwargs)

        demo.load(
            fn=_refresh_global_status,
            inputs=[incognito_chk],
            outputs=[health_bar_md, app_log_box, runtime_overview_md],
            queue=False,
        )
        load_params = set(inspect.signature(demo.load).parameters.keys())
        theme_load_kwargs: Dict[str, Any] = {"fn": None, "inputs": [], "outputs": []}
        if "js" in load_params:
            theme_load_kwargs["js"] = _INIT_THEME_JS
        elif "_js" in load_params:
            theme_load_kwargs["_js"] = _INIT_THEME_JS
        if "queue" in load_params:
            theme_load_kwargs["queue"] = False
        demo.load(**theme_load_kwargs)

        # Lightweight non-blocking top status bar polling (5s cached read, skip unchanged DOM updates)
        timer_cls = getattr(gr, "Timer", None)
        if timer_cls is not None:
            try:
                _last_health_bar_state = {"val": ""}

                def _poll_health_bar_cached():
                    val = controller.health_monitor.format_status_bar()
                    if val == _last_health_bar_state["val"]:
                        return gr.update()
                    _last_health_bar_state["val"] = val
                    return val

                timer_params = set(inspect.signature(timer_cls.__init__).parameters.keys())
                timer_kwargs: Dict[str, Any] = {"value": 5.0}
                if "active" in timer_params:
                    timer_kwargs["active"] = True
                health_timer = timer_cls(**timer_kwargs)
                tick_params = set(inspect.signature(health_timer.tick).parameters.keys())
                tick_kwargs: Dict[str, Any] = {
                    "fn": _poll_health_bar_cached,
                    "inputs": [],
                    "outputs": [health_bar_md],
                }
                if "queue" in tick_params:
                    tick_kwargs["queue"] = False
                if "show_progress" in tick_params:
                    tick_kwargs["show_progress"] = "hidden"
                health_timer.tick(**tick_kwargs)
            except Exception:
                pass
    return demo


def launch_private_gradio_ui(
    controller: WorkbenchController,
    web_ui_port: int = 7860,
    llama_server_port: int = 18080,
    ui_display_mode: str = "window",
    session_namespace: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, int]:
    """Launch Gradio strictly on `127.0.0.1` (`share=False`) with Colab `proxyPort` private window."""
    if session_namespace is not None:
        old_app = session_namespace.get("GRADIO_DEMO_APP")
        if old_app is not None:
            try:
                old_app.close()
            except Exception:
                pass

    demo = build_gradio_app(controller)
    demo.queue(default_concurrency_limit=2)

    _share_public_tunnel = False
    assert _share_public_tunnel is False, "安全红线：严禁开启 Gradio 公网分享链接！"

    actual_port = pick_free_port(
        int(web_ui_port), exclude_ports=(8080, int(llama_server_port))
    )

    allowed_dirs = [
        str(controller.book_runner.export_dir.resolve()),
        str(controller.history_store.root.resolve()),
        str(Path(tempfile.gettempdir()).resolve()),
    ]
    import gradio as gr

    ui_theme = _build_ui_theme(gr)
    launch_kwargs: Dict[str, Any] = {
        "server_name": "127.0.0.1",
        "server_port": int(actual_port),
        "share": _share_public_tunnel,
        "inline": False,
        "prevent_thread_lock": True,
        "quiet": False,
        "allowed_paths": allowed_dirs,
        "css": UI_CUSTOM_CSS,
    }
    supported_params = set(inspect.signature(demo.launch).parameters.keys())
    if ui_theme is not None and "theme" in supported_params:
        launch_kwargs["theme"] = ui_theme
    if "show_api" in supported_params:
        launch_kwargs["show_api"] = False
    if "ssr_mode" in supported_params:
        launch_kwargs["ssr_mode"] = False
    if "strict_cors" in supported_params:
        launch_kwargs["strict_cors"] = False

    # Ensure local loopback bypasses system HTTP proxies (fixes Gradio 5 startup-events 400 on VPN/proxy hosts)
    for _env_key in ("NO_PROXY", "no_proxy"):
        existing = [x.strip() for x in os.environ.get(_env_key, "").split(",") if x.strip()]
        for host in ("127.0.0.1", "localhost"):
            if host not in existing:
                existing.append(host)
        os.environ[_env_key] = ",".join(existing)

    demo.launch(**{k: v for k, v in launch_kwargs.items() if k in supported_params})

    for _ in range(30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.3)
            if sock.connect_ex(("127.0.0.1", int(actual_port))) == 0:
                break
        time.sleep(0.25)

    ui_mode = str(ui_display_mode or "window").strip().lower()
    controller.logger.log(
        "WEBUI",
        f"Gradio Pro 已在本地回环 127.0.0.1:{actual_port} 非阻塞启动 (share=False, display_mode={ui_mode})",
    )

    try:
        from google.colab import output as colab_output  # type: ignore
        from IPython.display import HTML, Javascript, display
        import json as _json

        if ui_mode == "iframe":
            controller.logger.log(
                "WEBUI",
                f"已按 UI_DISPLAY_MODE=iframe 在当前单元格内嵌打开私密页面 (port={actual_port})",
            )
            colab_output.serve_kernel_port_as_iframe(int(actual_port), height="900")
        elif ui_mode == "window_legacy":
            controller.logger.log(
                "WEBUI",
                f"已按 UI_DISPLAY_MODE=window_legacy 调用 serve_kernel_port_as_window({actual_port})",
            )
            colab_output.serve_kernel_port_as_window(int(actual_port))
        else:
            proxy_url = str(
                colab_output.eval_js(
                    f"google.colab.kernel.proxyPort({int(actual_port)}, {{'cache': false}})"
                )
            ).strip()
            controller.logger.log(
                "WEBUI",
                f"已通过 google.colab.kernel.proxyPort({actual_port}) 生成 Google 账号专属私密新标签页入口",
            )
            safe_href = html.escape(proxy_url, quote=True)
            display(
                HTML(
                    f'<div style="margin:10px 0;padding:14px 16px;border-radius:10px;'
                    f'border:1px solid #3b82f6;background:rgba(59,130,246,0.08);font-family:sans-serif;">'
                    f'<div style="font-size:14px;font-weight:600;margin-bottom:8px;">'
                    f"🔒 私密翻译工作台 Pro 已就绪（仅当前登录 Google 账号可访问，零公网暴露）</div>"
                    f'<a href="{safe_href}" target="_blank" rel="noopener noreferrer" '
                    f'style="display:inline-block;padding:8px 16px;border-radius:6px;'
                    f'background:#2563eb;color:#ffffff !important;text-decoration:none;font-weight:600;">'
                    f"↗️ 点击在独立新标签页打开 ACGN 翻译工作台 Pro</a>"
                    f'<div style="margin-top:8px;font-size:12px;opacity:0.82;">'
                    f"提示：若浏览器拦截自动弹窗，请点击上方按钮打开；若遇严格策略可在 Cell 1 将 "
                    f"<code>UI_DISPLAY_MODE</code> 设为 <code>iframe</code>。</div></div>"
                )
            )
            display(
                Javascript(
                    f"try {{ window.open({_json.dumps(proxy_url)}, '_blank', 'noopener'); }} catch (e) {{}}"
                )
            )
    except ImportError:
        print(f"[本地调试提示] 非 Colab 环境，请直接浏览器访问: http://127.0.0.1:{actual_port}")

    if session_namespace is not None:
        session_namespace["GRADIO_DEMO_APP"] = demo
    return demo, actual_port


def create_workbench_controller(
    infer_client: BaseInferenceClient,
    health_monitor: RuntimeHealthMonitor,
    logger: StructuredLogger,
    storage_root: Optional[Path | str] = None,
    default_naming_policy: NamingPolicy | str = DEFAULT_NAMING_POLICY,
    default_chunk_chars: int = 380,
) -> WorkbenchController:
    """Wire persistence stores, book runner, and controller together."""
    root_path, storage_desc = resolve_storage_root(custom_root=storage_root)
    glossary_store = WorkGlossaryStore(root_path, initial_policy=default_naming_policy)
    history_store = TranslationHistoryStore(root_path)
    book_runner = BookTranslationRunner(
        infer_client=infer_client,
        history_store=history_store,
        logger=logger,
        export_dir=root_path / "exports",
    )
    return WorkbenchController(
        infer_client=infer_client,
        health_monitor=health_monitor,
        logger=logger,
        glossary_store=glossary_store,
        history_store=history_store,
        book_runner=book_runner,
        storage_desc=storage_desc,
        default_chunk_chars=default_chunk_chars,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="ACGN Colab Pro Private Translator Workbench")
    parser.add_argument("--mock", action="store_true", help="Run offline with MockInferenceClient")
    parser.add_argument("--tier", default="sakura-7b", help="Model tier id")
    parser.add_argument("--port", type=int, default=7860, help="Local Gradio port")
    parser.add_argument("--storage-dir", default="", help="Optional custom persistence directory")
    args = parser.parse_args()

    logger, client, monitor, _, llama_port = bootstrap_runtime(
        model_tier=args.tier,
        backend_mode="mock" if args.mock else "colab",
        web_ui_port=args.port,
    )
    controller = create_workbench_controller(
        infer_client=client,
        health_monitor=monitor,
        logger=logger,
        storage_root=args.storage_dir or None,
    )
    launch_private_gradio_ui(
        controller=controller,
        web_ui_port=args.port,
        llama_server_port=llama_port,
        ui_display_mode="window",
    )
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        monitor.stop()


if __name__ == "__main__":
    main()
