# Project Handoff

- **Updated**: 2026-12-03 00:34
- **Branch / Git**: `main...origin/main` (HEAD `5e3cd78`, prev `322da2f`; uncommitted: `M PHASE2_TASKLIST.md`, `M README.md`, `?? HANDOFF.md`, `?? acgn_colab_pro.ipynb`, `?? clients/`, `?? core/`, `?? health/`, `?? storage/`, `?? tests/`, `?? ui/`)
- **Status**: `Ready for Manual Acceptance & Git Commit (P0 & P1 Complete; 22/22 Tests Passed)`

## 1. 项目定位与当前阶段
- **项目定位**：面向 Google Colab T4 与本地离线 Mock 模式的日译中 ACGN / 百合同人私密翻译工作台（品牌名 `TaroColabTrans`，支持人名与称谓策略、逐段双语精修、作品隔离术语库、`.txt`/`.epub` 整书异步翻译与四格式双通道导出）。
- **当前阶段**：阶段一演示版（`acgn_colab_demo.ipynb`）与阶段二模块化正式版（`acgn_colab_pro.ipynb` + `core/`、`clients/`、`storage/`、`health/`、`ui/`、`tests/`）均已落盘，且本轮已完成 **P0（双通道导出与非阻塞轮询）** 与 **P1（`TaroColabTrans` UI 全面重构与 Gradio 5 实机兼容修复）**；本地 Mock 测试残留（`.acgn_data/history.sqlite3`）已清空、预览服务已停止，当前按约定停在 Git 提交之前。

## 2. 立马要做的下一步 (Next Actions)
1. **[P0] 本地 Mock 实机人工验收**
   - 启动命令：`uv run --offline --with "gradio>=4.44,<6" python -m ui.app --mock --port 7860`（首次联网环境可去掉 `--offline`）。
   - 核对要点：Word 风格吸顶顶栏与 `34px` 遥测条、浅色/中性炭黑暗色主题切换与刷新持久化、无痕图标按钮（琥珀高亮/悬浮说明）与写入拦截、Tab 1 逐段精修/点击行联动、Tab 2 紧凑上传区 + 统一「📥 译本导出」（浏览器 Blob 直链下载 vs 转存存储）、Tab 3 术语表空白预置行与表单排版、全页任意位置滚轮滚动。
2. **[P1] 整理并提交阶段二与 UI 改版变更**
   - 检查 `git status`（核对 `.acgn_data/` 与临时文件未纳入跟踪，`.gitignore` 已生效），视实测反馈微调后整理提交 `acgn_colab_pro.ipynb`、`core/`、`clients/`、`health/`、`storage/`、`ui/`、`tests/` 及文档更新。
3. **[P2] Google Colab T4 真实端到端回归**
   - 在 Colab T4 运行 `acgn_colab_pro.ipynb`，实测 Google Drive 挂载/回退、`proxyPort` 私密窗口、`gr.Timer` 状态轮询、Blob 导出 `.epub`/`.txt`（验证绕开 `/file=` 断流）及 `keep_jp_names_and_honorifics` 出词效果。

## 3. 已完成与关键文件
- **P0 — 双通道导出、轻量遥测与 Gradio 5 实机兼容修复**：
  - `core/book_pipeline.py`：`BookTranslationRunner` 新增纯内存 `export_bytes(fmt)` 与无痕拦截版 `export_to_storage(fmt, incognito)`，保留 `export_file()` 兼容旧调用。
  - `health/monitor.py`：`scrape_metrics_once` 超时缩短至 `0.8s`（异常时保留上次活跃值）；`query_gpu_snapshot` 超时缩短至 `1.2s` 并加入 `4s` 线程安全 TTL 缓存（`max_cache_age_sec=4.0`），精简单行遥测条格式。
  - `ui/app.py`：新增 `WorkbenchController.export_book_unified`、`prepare_browser_download`、`save_book_export_to_storage`；前端通过 `.then(..., js=_BROWSER_BLOB_DOWNLOAD_JS)` 以 `Blob` + `URL.createObjectURL` 直推下载并附兜底按钮，绕开 Colab `proxyPort` `/file=` 断流；接入兼容 Gradio 4.44+/5.x 的 `gr.Timer(value=3.0, queue=False, show_progress="hidden")` 静默轮询状态栏。
  - `ui/app.py` Gradio 5 排障修复：`_on_bilingual_row_select` 运行时写入 `gr.SelectData` 注解避免 `from __future__ import annotations` 触发 `NameError`；`launch_private_gradio_ui` 自动向 `NO_PROXY`/`no_proxy` 注入 `127.0.0.1,localhost`，规避本机代理导致 `startup-events` 400。
- **P1 — `TaroColabTrans` UI 美化与五标签页重构 (`ui/app.py`)**：
  - 品牌与全局体验：更名为 `TaroColabTrans`，新增页脚 `© 2026 TaroColabTrans · Co-crafted by Taro & Antigravity · Powered by Google Colab`；全宽 Edge-to-Edge 工作台 + `position: fixed` 吸顶顶栏 + `34px` 遥测条 + `overscroll-behavior: none` 禁用橡皮筋回弹及全页滚轮修复。
  - 视觉系统：四类表面语义（可写实框 / 只读轻虚框 / 说明透明底线 / 壳层冷石）+ 一键浅色/中性炭黑暗色主题切换（`☾`/`☀` + `localStorage("acgn_theme")` 记忆）+ Chrome 无痕图标按钮。
  - 五标签页精简：Tab 1 樱雾玫瑰原文顶条 + 天青/靛蓝译文顶条 + `276px` 工具栏（展开不变形）+ 4 列窄序号/耗时总览表（柔光状态点）；Tab 2 紧凑上传区（隐藏空 `book_meta_md`）+ 章节全选/清空置顶 + 整书参数折叠 + 右栏合并「📥 译本导出」；Tab 3–5 术语表锁定表头、空表预置 1 空白可编辑行、表单紧凑对齐并去除 `div.form` 灰底透出。
- **核心骨架与测试入口**：
  - 入口与模块：`acgn_colab_pro.ipynb`、`acgn_colab_demo.ipynb`、`clients/inference.py`、`core/{config,logger,chunker,prompts,qc,book_io,book_pipeline}.py`、`storage/{paths,glossary_store,history_store}.py`、`health/monitor.py`、`ui/app.py`。
  - 验证命令：全量离线单测 `python3 -m unittest discover -s tests -v` **22/22 全部通过**（含新增双通道导出、stub Gradio 全量接线与 GPU TTL 缓存单测）。

## 4. 关键决策、约束与已知坑点
- **隐私与安全红线**：`share=False` 严禁开启公网穿透，Gradio 仅绑定 `127.0.0.1`（Colab `window` 模式走 `proxyPort`）；`app_events.log` 与内存日志缓冲严禁记录日文原文、中文译文或术语正文；无痕模式下 `export_to_storage` 与历史写入均被拦截。
- **命名策略与质检铁律**：优先级 `手动/作品术语表显式条目 > UI 命名策略自动锁定 > 模型默认译法`；`Sakura v1.0` 保持官方微调 `System` 主体不变，靠 `[Glossary]` 同名对锁住原名与敬称；后处理不做繁简转换。
- **Gradio 4/5 兼容与实机环境坑点**：
  - 文件顶部启用了 `from __future__ import annotations`，回调签名若依赖 Gradio 特殊注入类型（如 `gr.SelectData`）必须运行时赋 `__annotations__`，否则 Gradio 5 `get_type_hints()` 会报 `NameError`。
  - 本机存在 HTTP 代理环境变量时会导致 Gradio 5 `startup-events` 400，需维持 `NO_PROXY`/`no_proxy` 包含 `127.0.0.1,localhost`。
  - `build_gradio_app` / `launch_private_gradio_ui` 通过 `inspect.signature` 探测 `css`/`theme`/`show_api`/`ssr_mode`/`strict_cors`/`Timer`/`queue`，后续改动不可破坏 Gradio 4.44+ 与 5.x 双兼容及 `gr.Dataframe(..., type="array")`。

## 5. 交接日志 (Latest 5)
- `2026-12-03`: 完成 P0（纯内存双通道 Blob/存储导出、`0.8s`/`1.2s+4s TTL` 非阻塞遥测与 `gr.Timer` 轮询）及 P1（`TaroColabTrans` 吸顶顶栏、深浅主题、五标签页重构与 Gradio 5 `SelectData`/`NO_PROXY` 修复）；`22/22` 离线单测全过，已清空 `.acgn_data/history.sqlite3` 并停在提交前等待人工实测。
- `2026-12-02`: 刷新交接基线（无代码变更）；规划 P0（双通道导出、状态栏非阻塞轮询）、P1（UI 重构）及 P2 Colab T4 回归。
