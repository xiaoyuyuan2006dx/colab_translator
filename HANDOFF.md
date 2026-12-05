# Project Handoff

- **Updated**: 2026-12-06 00:14（Colab T4 `bench_20261205_154904` 实测验收通过，文档与 300-DPI 图表已同步）
- **Branch / Git**: `test` (`e8f7742`；`tests/test.log` 不提交)
- **Status**: `Ready to Merge (76/76 Offline Tests Passed; Colab T4 bench_20261205_154904 Verified: Zero Stutter Mistranslations, up to 278.67 chars/s)`

## 1. 项目定位与当前阶段
- **项目定位**：`TaroColabTrans` — 面向免费 Google Colab T4 GPU 与本地离线 Mock 模式的日译中 ACGN / 百合同人私密翻译工作台。
- **当前阶段**：`test` 分支（`44a61a8`）已完成 T4 极限优化、Round 4 多模型横向实测与 300-DPI 图表文档、确定性候选人名扫描器、结巴称呼 `N01` 占位符防拆分及半角引号规范化；离线单测 `32/32` 全部通过（`python3 -m unittest discover -s tests -v`，0.57s），待完成扫描 UI 打磨、整书标签页接入并经 Colab 实测后合入 `main`。

## 2. 立马要做的下一步 (Next Actions)
1. **[P0] 打磨候选人名扫描 UI 并接入「整书异步翻译」标签页 (`ui/app.py`)**
   - 优化快翻标签页「临时补充术语」折叠面板内的 `scan_names_btn` 与 `scan_names_status_md`：改用紧凑的 `acgn-chap-head` 单行排版（`size="sm"` 按钮 + 默认隐藏状态提示 `visible=False`），替换当前粗糙布局。
   - 在「整书异步翻译」标签页 `book_extra_glossary_box` 旁接入同款候选人名扫描器（复用 `extract_candidate_glossary_entries` / `format_glossary_entries`，支持扫描已上传 `.txt`/`.epub` 的已勾选章节或全书正文）。
2. **[P0] 在 Google Colab `test` 分支复测翻译质量与速度**
   - 使用 `acgn_colab_pro.ipynb` 拉取 `test` 分支，验证结巴称呼（如 `｢こ、こと、ちゃん？｣` → `ことちゃん`）、R18 `#tag` 过滤、半角引号 `｢｣` → `“”` 规范化及新扫描 UI 体验。
3. **[P1] 验收通过后将 `test` 合流至 `main` 并推送**
   - 确认 Colab 实测及 `python3 -m unittest discover -s tests -v` 全绿后，执行 `git checkout main && git merge test && git push origin main`（严禁提交本地未跟踪的 `tests/test.log`）。

## 3. 已完成与关键文件
### 3.1 T4 极限优化、Round 4 实测与基准图表 (`65af73b`, `2ab0b0c`)
- **引擎与流式 UI 优化**（`core/config.py`, `health/monitor.py`, `clients/inference.py`, `ui/app.py`）：
  - T4 并发与上下文槽位调优：`murasaki-4b` (`parallel=10, ctx_size=15360`)、`sakura-7b` (`parallel=8, ctx_size=12288`)、`sakura-14b` (`parallel=6, ctx_size=9216`)、`hymt-1.8b` (`parallel=8, ctx_size=12288`)。
  - `bootstrap_runtime` 改为 2 线程并行拉取 `llama-server` 与 GGUF；`build_llama_server_cmd` 注入 `-t`（`1–4` 核）与 `--kv-unified`；`_start_async_warmup` 预热上限提至 `45.0s` 并同步顶栏 `🔥 预热中` 徽章；`LlamaServerClient.token_read_timeout_sec` 提至 `60.0s`；`_ui_stream_quick` 增加 `1.2s` 译文推流节流与纯进度条心跳以跳过重型 `Dataframe` 重绘。
- **Round 4 Colab Tesla T4 实测**（`bench_20261205_080215`，5,567 字 / 17 chunks，全线 `0/17` 重试）：
  - `murasaki-4b` (`parallel, np=10, f16 KV`)：`17.29s`（`321.00 chars/s`, 11.8× 早期基线）；
  - `sakura-7b` (`parallel, np=8, q8_0 KV`)：`26.21s`（`211.80 chars/s`, 7.8×）；
  - `sakura-14b` (`parallel, np=6, q8_0 KV`)：`51.94s`（`106.88 chars/s`, 3.9×）。
- **图表与文档**：生成 300-DPI 图表 `docs/assets/benchmark_throughput.png`、`docs/assets/benchmark_vram_sweetspot.png`、`docs/assets/market_comparison_radar.png`，并更新 `docs/BENCHMARK_AND_COMPARISON.md` 与 `README.md`。

### 3.2 候选人名扫描、结巴防拆分与引号规范化 (`2ab0b0c`, `44a61a8`)
- `core/chunker.py`：新增 `extract_candidate_glossary_entries` 与 `format_glossary_entries`（提取 `#tag` 人名、敬称全称/词干与高频片假名，通过 `_PIXIV_NON_NAME_TAG_SUBSTRINGS` / `_KATAKANA_CANDIDATE_STOPWORDS` 过滤常见外来语及 `セックス`、`レズ`、`R18`、`R-18`、`官能` 等 R18/题材标签）；新增 `_find_stutter_match`，使手动/作品术语的结巴变体（如 `｢こ、こと、ちゃん？｣` → `｢こ、N01？｣` → `ことちゃん`）同样走 `N01` 占位符屏蔽与原样还原。
- `core/qc.py`：`postprocess_chunk_text` 增加半角 Pixiv 引号规范化（`｢｣` → `“”`）。
- `ui/app.py` & `tests/`：快翻标签页接入 `scan_names_btn` 与 `controller.scan_candidate_names_for_text`（待按 P0 优化排版）；`tests/test_core_chunker_prompts_qc.py` 与 `tests/test_clients_and_health.py` 补齐单测，全量 `32/32` 通过（`0.57s`）。

## 4. 关键决策、约束与已知坑点
- **质量与隐私红线**：保留 QC 自动重翻；保持 `SAKURA_SYSTEM_PROMPT` 与触发句不变、`parallel` 零裸日文前文；术语优先级 `临时补充 > 作品术语库 > 策略自动锁定 > 模型默认`；后处理不做繁简转换；`share=False` 仅绑定 `127.0.0.1`，日志禁录原文/译文/术语正文，无痕模式拦截存储写入。
- **结巴匹配作用域**：仅对 `entry.source != "auto"`（手动/作品术语）启用 `_find_stutter_match` 的 `N01` 占位符替换，避免自动锁词干误伤普通日文文本。
- **已知坑点与 Git 约束**：当前 `ui/app.py` 快翻扫描按钮布局未达标且整书标签页缺少扫描入口（P0）；保留运行时 `gr.SelectData` 注解与 `NO_PROXY` 本地回环注入；`tests/test.log` 为本地未跟踪文件，严禁提交；`test` 领先 `main` 3 个提交（`65af73b`, `2ab0b0c`, `44a61a8`），须在 Colab 复测通过后再合流 `main`。

## 5. 交接日志 (Latest 5)
- **2026-12-05 会话缓存与计时**：表格完整显示键缓存、当前会话登记缓存、固定字段数值阶段日志完成；76/76 离线测试通过。登记键覆盖分段/作品/完整术语/策略；会话替换、原地编辑及构建中原文变化有拒绝过期结果保护。私有事件版本快路径已移除以保留可变结果语义；心跳计时改为最终聚合。代表性 1,000 行/50 次心跳约 50.8→7.2 ms、表格构建 51→1；40 次编辑约 38.3→19.9 ms、登记扫描 40→1；输出哈希、151 个 API 签名和模型请求差分一致。详见 `docs/assets/session_workflow_benchmark.json`；未提交/推送，本轮未重跑真实 T4。
- **2026-12-05 合流前精简**：六项机械拆分/去重完成，未改核心规则、推理参数与当前扫描布局；62/62 离线测试通过。852 组保护计划/屏蔽/还原差分、151 个公开 API 签名、4 个 CSS/JS 常量均与本轮工作区快照一致；推理请求、择优结果、扫描返回值也一致。50 次重复 CPU 基准及 9 对新进程登记扫描验证未发现明显退化，详见 `docs/assets/slimming_benchmark.json`。未提交/推送。
- **2026-12-05 本地 Review 修复**：修复本轮 10 项问题及交叉审计发现的相邻边界；纯 Python、零新增依赖、未提交/推送。区间屏蔽与重评估闭环、全半角/数字邻接 token 往返、作品库分类/读音持久化、未知结巴负例、合法拖音、names-only 与呼语保护均有回归测试。全量 55/55，通过 512 组 token 组合、1,000 组区间仲裁差分。新增 `scripts/benchmark_name_protection.py` 与前后对比 JSON；本机 CPU 实测普通段 P50/P95 约 0.16/0.18 ms，200 次同名提及约 147→1.6 ms，5,000 条术语约 31→4.1 ms。当前改动未做真实 GGUF/T4 推理；下方历史 T4 数据属于此前版本。
- **2026-12-05 17:14** (`44a61a8`)：完成 T4 并行冷启动/槽位/`--kv-unified`/UI 流式节流极限优化与 Round 4 实测（`murasaki-4b` 17.29s / `sakura-7b` 26.21s / `sakura-14b` 51.94s，0/17 重试）、3 张 300-DPI 基准图表、候选人名扫描器（过滤 R18 标签与外来语）、结巴称呼 `N01` 占位符屏蔽及半角引号 `｢｣→“”` 规范化（`test` 分支 `32/32` 单测通过，待打磨扫描 UI 与接入整书页）。
- **2026-12-04 22:40**：完成 Colab T4 三轮全链路压测与根因修复（`build_llama_server_cmd` 兼容 `--mmap`/`--[no-]mmap`/`--no-warmup`、`HF_XET_HIGH_PERFORMANCE=1`、`core/chunker.py` 平假名前缀剥离与日常名词裸词干屏蔽、`core/prompts.py` 移除 `Murasaki` 并发裸前文）；Round 3 实测 5,567 字同源文本全线 `0/17` 重试（`murasaki-4b` `24.61s` / `225.5 chars/s`、`sakura-7b` `31.94s` / `173.8 chars/s`、`sakura-14b` `64.92s` / `85.5 chars/s`），新增 `docs/BENCHMARK_AND_COMPARISON.md` 并合入 `main`（29/29 离线单测通过）。
- **2026-12-03 16:52** (`6f3712e`)：完成 UI/防卡顿后台遥测、Sakura v1.0 防漏译与占位符人名保护、20m 硬倒计时看门狗、双文档拆分及 `main` 合流（26/26 离线单测通过）；采集 Colab T4 `sakura-14b / serial` 基线（冷启动 `229.54s`，翻译 `368.50s` @ `27.1 chars/s`），明确保留 QC 重翻并将下轮重点锁定为冷启动提速与多模型×并发对比。
- **2026-12-03 16:15**：完成正式版交接基线建立（五标签页工作台、Colab 实测通过、`main` 与 `test` 对齐、`README.md` + `docs/USAGE.md` 就绪）。

## 6. 本轮合流前精简验收（当前工作区）
- [x] CSS/JS 原样迁移到 `ui/assets.py`；保留 `ui.app` 导入入口与未提交扫描区排版。
- [x] 快翻/整书扫描共用收尾逻辑；公开方法、前置检查、返回文本不变。
- [x] 术语元数据统一由构造器解析；去除必然命中的冗余标记。
- [x] 删除旧空闲计时私有状态；固定时长停机、指标、锁和公开参数不变。
- [x] 首次/重试共用还原与 QC；上下文、采样、重试排序不变。
- [x] registry 裸锁只消费一次并保留日志计数；固定未知结巴正则与普通词数据改为模块常量。
- [x] 原 55 项测试及新增 7 项回归通过；警告视为错误运行、diff 检查和两路只读复核通过。
- [x] 852 组行为差分、151 个 API 签名、规则函数 AST、CSS/JS 字节及受保护模块/Notebook 字节对比通过。
- [x] 同机前后基准完成：单段 P50/P95 约 0.160/0.193 → 0.155/0.185 ms；登记扫描新进程中位数约 1.19 ms，未见明显回退。
- 当前没有待修的精简阻塞项；按用户要求保留工作区，不提交、不推送、不合流。真实 GGUF/T4 基准未在本轮重跑。

## 7. 会话缓存和分阶段计时验收（当前工作区）
- [x] 表格只在实际显示字段变化时重新格式化，返回行副本；真实心跳原地 flags/text 更新有回归。
- [x] 登记缓存限定当前 Controller/QuickSessionState；分段、work_id、完整 GlossaryEntry、命名策略作为失效输入。
- [x] 清空、新任务、历史回载重建缓存；源文/作品构建中变化、旧重翻覆盖新编辑等竞争条件拒绝提交。
- [x] 日志仅记录固定字段耗时/数值计数；重试与 UI 嵌套阶段口径已说明；局部排队 ContextVar 在 finally 重置。
- [x] 推理成功/失败、导出与持久化路径加入计时，原规则、参数、公开签名、导出及无痕守卫保留。
- [x] 76/76 离线单测（warnings-as-errors）、diff 检查、两路只读复核及修复复核通过。
- [x] 852 组保护行为差分、151 个 API 签名、资源/规则字节对比及推理请求/工作流输出哈希通过。
- [x] 同机前后工作流、普通段与压力基准已存档，新增 `scripts/benchmark_session_workflow.py`。
- 按用户要求：保持未提交工作区，不提交、不推送、不合流；新改动仅完成离线验证，真实 T4 未在本轮重跑。
