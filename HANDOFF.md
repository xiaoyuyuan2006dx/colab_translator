# Project Handoff

- **Updated**: 2026-12-04 22:40
- **Branch / Git**: `main` 与 `test` 对齐（已合入冷启动优化、平假名人名锁定去误伤、Murasaki 并发防重译与实测基准文档）
- **Status**: `Production Ready (29/29 Offline Tests Passed; Colab T4 Multi-Model Round 3 Verified: 0/17 Retries, up to 225.5 chars/s)`

## 1. 项目定位与当前阶段
- **项目定位**：`TaroColabTrans` — 面向 Google Colab T4 与本地离线 Mock 模式的日译中 ACGN / 百合同人私密翻译工作台。
- **当前阶段**：五标签页工作台、防卡顿后台遥测、Sakura v1.0 防漏译与 ASCII 占位符人名保护、20 分钟硬倒计时看门狗、双文档体系及 `acgn_colab_pro.ipynb` 自动拉取/更新已合入 `main`（保留 `test` 分支），离线单测 26/26 全部通过（`python3 -m unittest discover -s tests -v`）。
- **本轮与下轮核心焦点**：已完成 Colab T4 `sakura-14b / serial` 首份冷启动与翻译速度基线采集（冷启动 `229.54s`，翻译 `368.50s`）；**下轮主攻「后期能否提速」**，围绕压缩冷启动、多模型×并发模式横向对比及推理吞吐/重翻精准度微调展开。

## 2. 立马要做的下一步 (Next Actions)
1. **[P0] 压缩冷启动耗时（目标把 `229.54s` 压到 `< 90s`）**
   - 排查并修复 `health/monitor.py` 中 `launch_and_wait_llama_server` 首次 `max_tokens=1` 预热卡死 `60.06s` 超时（`TimeoutError`）的问题：确认是否受代理或同步阻塞影响，改为短超时或后台异步预热，直接省掉 `60s`。
   - 实测给 `build_llama_server_cmd` 增加 `--no-mmap` 在 Colab 虚拟盘上装载 `14B` 权重，验证能否将 `93.31s` 压到 `15–25s`。
   - 评估将 `llama-server` 预编译包或 GGUF 权重（`7807.0 MB`，当前下载 `51.50s`）可选缓存至 Google Drive 以跳过重复下载。
2. **[P0] 多模型 × 并发模式横向速度基准测试（同源 2 章 / 9,996 字测试文本，Colab T4）**
   - 实测以下组合并与已记录的 Baseline #1（`sakura-14b / serial`, `368.50s`）输出完整速度/质量对比表：
     - `sakura-14b (parallel, np=4)`
     - `sakura-7b (parallel, np=6)`
     - `sakura-7b (serial)`
     - `murasaki-4b (parallel, np=6)`
3. **[P1] 推理吞吐与重翻精准度微调**
   - 保留 QC 自动重翻底线，同时排查 `placeholder_missing` 触发原因（Ch1 的 3 次重试中占 2 次），并优化 `14B` 在 T4 剩余 `~6.8GB` 显存下的 `ctx_size` / `-np` 与 KV cache 配比，进一步提升有效 `chars/s`。

## 3. 已完成与关键文件
### 3.1 Colab T4 Benchmark Baseline #1（`sakura-14b / serial`, Tesla T4 15360 MiB）
- **冷启动总耗时：`229.54s`**（另 WebUI + `proxyPort` 额外 `44s`）
  - 依赖安装 `2.75s` + `llama-server` `5.91s` + `cudart` `12.59s` + 权重下载 `7807.0 MB`（`51.50s` @ `151.6 MB/s`）+ 显存装载 `93.31s`（`VRAM +8485 MiB`, `cuda_verified`）+ **首次预热 `TimeoutError 60.06s`**。
- **翻译耗时（2 章 / 29 chunks / 共 9,996 字，`mode=serial`, `concurrency=1`, `policy=keep_jp_names_and_honorifics`）**
  - Ch1：23 chunks / 8,069 chars / `309.11s` / `26.1 chars/s` / `retries=3`（`kana_leak:1`, `placeholder_missing:2`）
  - Ch2：6 chunks / 1,927 chars / `59.31s` / `32.5 chars/s` / `retries=0`（`clean`）
  - **Total**：**`368.50s`**（**`27.1 chars/s`**），稳定 GPU 生成 **`16.5–16.7 tok/s`**（`prompt eval ~560–600 tok/s`，无 CPU 回退），非重试 chunk 平均 **`11.0s`**。

### 3.2 关键交付物与代码索引
- **入口与文档**：`acgn_colab_pro.ipynb`（Cell 1 默认 `GIT_REPO_URL`、`GIT_BRANCH="main"`、`CHECK_AND_UPDATE=True`，自动 clone/fetch 并清理 `sys.modules` 缓存）、`acgn_colab_demo.ipynb`（极简体验版）、`README.md`、`docs/USAGE.md`（已删 `PHASE2_TASKLIST.md`、`tests/test.txt` 及本地 `.acgn_data/history.sqlite3*`）。
- **UI 与防卡顿遥测**（`ui/app.py`, `health/monitor.py`）：
  - 移除顶栏冗余 `tier.description`；修复无痕 SVG 图标显隐（清空内层背景 + `z-index: 3` 内联 SVG `background-image`，覆盖明暗/悬停/选中态）；5 标签栏定宽 `grid-template-columns: repeat(5, 168px)` 零水平位移；`.acgn-meta-line` 与 `.acgn-telemetry-strip` 改为静态禁滚动单行容器；20 分钟硬运行时倒计时看门狗（不重置、分钟显示、Mock 隐藏，`9c8191a`）。
  - `/metrics` HTTP 探测与 `nvidia-smi` 移入 `5s` 后台守护线程，`get_cached_metrics()` 与 `format_status_bar()` 变为 `0ms` 内存读取；去重 `5s` `gr.Timer` 并节流流式心跳（心跳仅更新进度条）。
- **翻译核心、人名锁定与导出**（`core/chunker.py`, `core/prompts.py`, `core/config.py`, `clients/inference.py`, `core/book_pipeline.py`, `core/book_io.py`）：
  - 优化平假名边界正则（如 `隣のまりちゃん`、`私はことねちゃん`）并新增整本词干发现 `discover_document_name_locks` + 双重锁定；ASCII 占位符屏蔽 + 语义角色注释，导出统一命名为 `stem_model_CN/CNJP`（`f35e650`, `74d149d`）。
  - 恢复 Sakura v1.0 官方提示词纯净度（`parallel` 零裸日文上下文；`serial` 官方多轮 `user -> assistant -> user`）；`DECODE_BASELINE.frequency_penalty = 0.0`（保留 `retry_frequency_penalty = 0.32`）；默认切分由 `500` 调至 `380` 字符（`999dbd3`）。
  - 双语 `.txt` 导出在日文块与中文块之间、以及双语组之间各增加 1 个空行。
- **核心目录与沉淀技能**：`clients/`、`core/`、`health/`、`storage/`、`tests/`、`ui/`；新增全局技能 `~/.gemini/config/skills/workbench-ui-design/SKILL.md`。

## 4. 关键决策、约束与已知坑点
- **关键用户决策（保留 QC 自动重翻）**：Baseline #1 仅 `10.3%` 触发率（`~12%` 额外耗时），属于高价值质量防线，**不能为提速关闭 QC 重翻**。
- **隐私红线**：`share=False` 严禁公网穿透，仅绑定 `127.0.0.1`；日志严禁记录原文、译文或术语正文；无痕模式拦截历史与存储写入。
- **Sakura 与命名铁律**：保持 `SAKURA_SYSTEM_PROMPT` 与官方触发句不变；`parallel` 模式不注入裸日文前文；术语优先级 `临时补充 > 作品术语库 > 策略自动锁定 > 模型默认`；后处理不做繁简转换。
- **Gradio 4/5 与已知坑点**：
  - `launch_and_wait_llama_server` 首次 `max_tokens=1` 预热在 Colab T4 易卡死 `60.06s` 超时，需优先消除；
  - 保留运行时 `gr.SelectData` 注解与 `NO_PROXY` 本地回环注入；
  - 保持 `main` 与 `test` 分支可用及 26/26 离线单测全部通过。

## 5. 交接日志 (Latest 5)
- **2026-12-04 22:40**：完成 Colab T4 三轮全链路压测与根因修复（`build_llama_server_cmd` 兼容 `--mmap`/`--[no-]mmap`/`--no-warmup`、`HF_XET_HIGH_PERFORMANCE=1`、`core/chunker.py` 平假名前缀剥离与日常名词裸词干屏蔽、`core/prompts.py` 移除 `Murasaki` 并发裸前文）；Round 3 实测 5,567 字同源文本全线 `0/17` 重试（`murasaki-4b` `24.61s` / `225.5 chars/s`、`sakura-7b` `31.94s` / `173.8 chars/s`、`sakura-14b` `64.92s` / `85.5 chars/s`），新增 `docs/BENCHMARK_AND_COMPARISON.md` 并合入 `main`（29/29 离线单测通过）。
- **2026-12-03 16:52** (`6f3712e`)：完成 UI/防卡顿后台遥测、Sakura v1.0 防漏译与占位符人名保护、20m 硬倒计时看门狗、双文档拆分及 `main` 合流（26/26 离线单测通过）；采集 Colab T4 `sakura-14b / serial` 基线（冷启动 `229.54s`，翻译 `368.50s` @ `27.1 chars/s`），明确保留 QC 重翻并将下轮重点锁定为冷启动提速与多模型×并发对比。
- **2026-12-03 16:15**：完成正式版交接基线建立（五标签页工作台、Colab 实测通过、`main` 与 `test` 对齐、`README.md` + `docs/USAGE.md` 就绪）。
