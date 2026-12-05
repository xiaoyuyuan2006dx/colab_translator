"""Literal CSS and JavaScript assets for the private workbench UI."""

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
    --accent: #7C69D6;
    --accent-hover: #6A57C4;
    --accent-bg: #F3F0FF;
    --accent-src: #E5B94C;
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
    --accent: #A78BFA;
    --accent-hover: #C4B5FD;
    --accent-bg: rgba(167, 139, 250, 0.16);
    --accent-src: #F2CC60;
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
    --border-color-accent: #A78BFA;
    --checkbox-background-color: #222730;
    --checkbox-label-background-fill: #1C2028;
    --checkbox-label-text-color: #F0F3F8;
    --table-even-background-fill: #181C22;
    --table-odd-background-fill: #14171D;
    --table-border-color: #252A34;
    --table-row-focus: rgba(167, 139, 250, 0.16);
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
.acgn-scan-box {
    background: transparent !important;
    border: none !important;
    border-radius: 0 !important;
    padding: 0 !important;
    gap: 5px !important;
}
.acgn-scan-box > .form,
.acgn-scan-box > div {
    gap: 4px !important;
    padding: 0 !important;
}
.acgn-scan-head {
    display: grid !important;
    grid-template-columns: minmax(0, 1fr) auto !important;
    gap: 6px !important;
    align-items: center !important;
    width: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    min-height: 24px !important;
}
.acgn-scan-head > * { min-width: 0 !important; margin: 0 !important; padding: 0 !important; }
.acgn-scan-head .acgn-sec-title,
.acgn-scan-head .prose,
.acgn-scan-head p {
    margin: 0 !important;
    padding: 0 !important;
    font-size: 11.5px !important;
    line-height: 1.2 !important;
}
.acgn-scan-head button {
    width: auto !important;
    min-width: 0 !important;
    white-space: nowrap !important;
    padding: 0 9px !important;
    height: 24px !important;
    min-height: 24px !important;
    font-size: 11.5px !important;
    font-weight: 600 !important;
    border-radius: 5px !important;
    line-height: 1 !important;
    background: var(--accent-bg) !important;
    color: var(--accent) !important;
    border: 1px solid color-mix(in srgb, var(--accent) 32%, transparent) !important;
    box-shadow: none !important;
    transition: background 0.15s ease, border-color 0.15s ease !important;
}
.acgn-scan-head button:hover {
    background: color-mix(in srgb, var(--accent) 16%, var(--bg-input)) !important;
    border-color: var(--accent) !important;
}
.acgn-scan-status {
    margin: 0 !important;
    padding: 3px 7px !important;
    border-radius: 5px !important;
    background: color-mix(in srgb, var(--accent) 8%, var(--bg-canvas)) !important;
    border: 1px solid color-mix(in srgb, var(--accent) 22%, transparent) !important;
}
.acgn-scan-status .prose,
.acgn-scan-status p {
    margin: 0 !important;
    padding: 0 !important;
    font-size: 11px !important;
    line-height: 1.35 !important;
    color: var(--text-main) !important;
}
.acgn-src-meta-bar,
.acgn-zh-meta-bar {
    display: grid !important;
    align-items: center !important;
    width: 100% !important;
    height: 28px !important;
    min-height: 28px !important;
    margin: 0 0 6px 0 !important;
    padding: 0 0 4px 0 !important;
    border-bottom: 1px solid var(--bd-meta) !important;
    box-sizing: border-box !important;
}
.acgn-src-meta-bar {
    grid-template-columns: minmax(0, 1fr) !important;
}
.acgn-zh-meta-bar {
    grid-template-columns: minmax(0, 1fr) auto !important;
    gap: 6px !important;
}
.acgn-src-meta-bar > *,
.acgn-zh-meta-bar > * { min-width: 0 !important; margin: 0 !important; padding: 0 !important; }
.acgn-src-meta-bar .acgn-meta-line,
.acgn-zh-meta-bar .acgn-meta-line {
    border-bottom: none !important;
    margin: 0 !important;
    padding: 0 2px !important;
    height: 22px !important;
    min-height: 22px !important;
    display: flex !important;
    align-items: center !important;
}
.acgn-zh-meta-bar button {
    width: auto !important;
    min-width: 0 !important;
    white-space: nowrap !important;
    height: 22px !important;
    min-height: 22px !important;
    padding: 0 8px !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    border-radius: 5px !important;
    line-height: 1 !important;
    background: var(--bg-input) !important;
    color: var(--text-sub) !important;
    border: 1px solid var(--bd-input) !important;
    box-shadow: none !important;
    transition: all 0.15s ease !important;
}
.acgn-zh-meta-bar button:hover {
    color: var(--accent) !important;
    border-color: var(--accent) !important;
    background: var(--accent-bg) !important;
}
.acgn-bi-table tbody tr:nth-child(even) {
    background: color-mix(in srgb, var(--bg-readonly) 55%, var(--bg-canvas)) !important;
}
.acgn-bi-table tbody tr:hover {
    background: var(--accent-bg) !important;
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
    font-family: "Hiragino Sans", "Yu Gothic", "Noto Sans JP", var(--acgn-font) !important;
    font-size: 15px !important;
    line-height: 1.85 !important;
    letter-spacing: 0.015em !important;
    padding: 12px 14px !important;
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
    font-family: "PingFang SC", "Noto Sans SC", "Microsoft YaHei", var(--acgn-font) !important;
    font-size: 15px !important;
    line-height: 1.88 !important;
    letter-spacing: 0.02em !important;
    padding: 12px 14px !important;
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
