# 项目进度与阶段二开发清单（Colab Pro 日译中 ACGN / 百合同人私密翻译工具）

> 最后更新时间：2026-12-02  
> 当前状态：**阶段一单文件 Demo（`acgn_colab_demo.ipynb`）与阶段二模块化正式版（`acgn_colab_pro.ipynb` + 6 大模块包 + 全套自动化单测）均已全部完成落盘并通过并行审查验收。**

---

## 一、阶段一已完成基线（`acgn_colab_demo.ipynb`）

根目录单文件轻量版 `acgn_colab_demo.ipynb` 已完成构建、实测排障与本地全套自动化验证，包含以下关键工程底座（阶段二拆分时直接继承，禁止回退）：

- [x] **零编译冷启动与 T4 CUDA 兼容**：自动匹配宿主机驱动 `(major, minor)` 版本（T4 优先选 CUDA 12.x 预编译包规避高版本 PTX 报错），并**同步拉取解压同 Release 下的 `cudart-llama-*` 配套运行库**至同一目录挂载 `LD_LIBRARY_PATH`，杜绝 `libggml-cuda.so` 缺失运行库静默回退 CPU。
- [x] **端口冲突自动避让**：默认避开 Colab 系统占用的 `8080`，采用 `18080` + `pick_free_port` 动态顺延探测空闲回环端口。
- [x] **`[LOAD]` 强校验与 `max_tokens=1` 预热**：`/health == 200` 后解析 `llama_server.log` 核验实际 GPU 卸载层数（`offloaded X/Y layers`），若卸载层数为 0 立即阻断并打印前 30 行原始日志；通过后自动发送一次 `max_tokens=1` 极短预热请求完成 CUDA 算子与 KV Cache 首次初始化。
- [x] **SSE 流式推理客户端与双层超时保护**：`_call_chat_completion` 使用 `stream=True` + `stream_options={"include_usage": True}` 逐分片读取，配置 **token 间隔读超时 `read=30.0s`** + **单段总耗时护栏 `180.0s`**，配合显式 `stop` 停用词与紧凑 `max_tokens` 上限（`128..768`），彻底解决首次/长段 `ReadTimeout (75s)`。
- [x] **Colab 私密新标签页直连与实时心跳**：Cell 1 支持 `UI_DISPLAY_MODE`（`window` / `iframe` / `window_legacy`，默认 `window`）；`window` 模式采用未弃用的 `google.colab.kernel.proxyPort(port, {'cache': false})` 生成当前登录 Google 账号专属鉴权新标签页入口（`share=False` 零公网暴露），配合 Gradio `strict_cors=False`、`ssr_mode=False`、0 秒 `[ENTRY]` 首帧回执、**1.5 秒 `/metrics` 实时心跳 `yield`** 及轻量按钮 `queue=False` 旁路刷新。
- [x] **日志落盘与严格隐私红线**：结构化日志同步写入内存环形缓冲与 `/content/acgn_runtime/app_events.log`，全程**绝不记录任何日文原文、中文译文或术语表正文**；后台线程每 30 秒监控真实推理指标，连续空闲满 120 分钟调用 `google.colab.runtime.unassign()` 自动释放 T4 GPU。

---

## 二、阶段二专项方案：人名与称呼保留日文原文（已对齐）

### 1. 核心目标与 UI 策略档位
在快翻/精修面板与整书翻译面板新增**命名与称谓策略（`naming_policy`）**三档选项（支持按作品记忆）：
1. **`keep_jp_names_and_honorifics`（保留日文原名与称呼）**：人物姓名（日文汉字、平/片假名）及日文称谓/敬称（`さん / ちゃん / くん / 様 / さま / 先輩 / せんぱい / 先生 / 殿 / 氏 / お姉さま / お兄様` 等）均原样保留日文，不音译、不意译。
2. **`keep_jp_names_only`（仅保留日文人名）**：人物姓名保留日文原字，常见称谓按中文轻小说习惯译出（如 `先輩→前辈`、`ちゃん→酱`）。
3. **`zh_localized`（常规中文汉化）**：人名与称谓均译为自然简体中文。

### 2. 优先级规则（最高优铁律）
> **`用户手动 / 作品术语表显式条目` > `UI 原名与称呼保留策略自动锁定` > `模型默认译法`**
- 只要作品术语表中明确配置了某词映射，无条件以作品术语表为准。
- 术语库管理页提供**「一键添加日文原名锁定」**快捷工具：粘贴日文角色名列表（每行一个名字）即可批量生成 `原名=原名` 锁定条目，解决纯姓名无敬称后缀时的首次出场锁定。

### 3. 三类模型家族针对性适配
- **Murasaki 系列（`murasaki-4b`）**：根据当前 `naming_policy` 动态切换 `System` 命名规范条款，并配合动态术语表双重约束。
- **Sakura v1.0 系列（`sakura-7b` / `sakura-14b`）**：**保持官方微调 `System` 主体不变**（防止破坏微调分布）；在分段预处理阶段通过正则提取当前段出现的「`词干 + 日文敬称后缀`」及独立称谓词，对未被用户术语表覆盖的片段自动生成**同名映射（`原文->原文 #保留日文原称呼`）**动态拼入原生 `[Glossary]`，利用 Sakura 对术语表的最高服从权重精准锁住原名与敬称。
- **HY-MT1.5 系列（`hymt-1.8b`）**：将用户命中术语与自动提取的原名/敬称同名对统一注入 `参考下面的翻译：\n{原文} 翻译成{译文}` 示例行中。

### 4. 质检（QC）与后处理连带改造
- **`kana_leak`（假名残留 `>6%`）白名单遮罩防误杀**：
  - 计算译文假名占比前，先将**当前段命中的术语表目标词（`dst`）、自动锁定的原名+敬称片段、以及策略允许保留的日文敬称后缀**从待检译文副本中遮罩剔除，**仅对剩余正文统计假名残留率**——杜绝假名角色名与敬称在短对话段误触发重试，同时继续拦截真正的日文整句漏翻。
- **后处理与“他”字告警保护**：
  - 后处理仅执行可选引号规整（`「」→“”`、`『』→‘’`），绝不对日文汉字原名（如 `高松燈 / 美鈴 / 千早愛音`）做繁简字转换。
  - 百合同人 `male_pronoun_detected` 检测前同步剔除已锁定的日文专有名词片段与常规安全复合词（`其他/吉他/他人` 等），避免误报且绝不篡改译文正文。

---

## 三、阶段二完整开发任务清单（Tasklist — 已全部完成）

根目录 `acgn_colab_demo.ipynb` 已原样保留作为阶段一单文件独立备份，阶段二模块化实现全部完成：

- [x] **Step 1 — 搭建模块化目录骨架与基础配置日志层**
  - 已建立包结构：`core/`、`clients/`、`storage/`、`health/`、`ui/`、`tests/`。
  - 已实现 `core/config.py`（4 档模型规格、解码基线、三档命名策略枚举）与 `core/logger.py`（内存环形缓冲 + 文件同步 + 零正文隐私红线）。
- [x] **Step 2 — 拆分分段器、三模型提示词与「日文原名/称呼保留」质检引擎**
  - 已实现 `core/chunker.py`（自然段与闭合引号无损切分、偏移量级手动术语最高优覆盖、日文敬称/姓名片段精准提取与同名锁定合并，排除了常见日常词与否定动词误匹配）。
  - 已实现 `core/prompts.py`（`Murasaki` 动态命名规范、`Sakura v1.0` 官方微调 `System` 不变 + `[Glossary]` 动态同名对注入、`HY-MT1.5` 参考翻译行注入）。
  - 已实现 `core/qc.py`（支持空格隔离白名单遮罩的 `kana_leak` 检测、复读/拒答/长度比检测、直角引号规整且不改繁简汉字、百合同人“他”字只读告警）。
- [x] **Step 3 — 实现 `colab` / `mock` 双推理客户端与运行健康监控**
  - 已实现 `clients/inference.py`：统一异步流式客户端接口 `BaseInferenceClient`，包含真实 SSE 流式客户端 `LlamaServerClient`（`read=30s` 分片读超时 + `180s` 单段总超时 + 1.5s 心跳 + 单段独立调参重翻接口）与离线确定性客户端 `MockInferenceClient`。
  - 已实现 `health/monitor.py`：封装预编译 CUDA 包 + `cudart` 配套库下载、GPU 层数核验、`max_tokens=1` 预热、PID 命令行安全校验与 2h 真实推理空闲自动 `unassign()` 看门狗。
- [x] **Step 4 — 开发 Google Drive / 本地双兼容持久化层（`storage/`）**
  - 已实现 `storage/paths.py`：Colab 已挂载 Drive 时自动使用 `/content/drive/MyDrive/ACGN_Translator/`，否则自动回退至 `./.acgn_data/`。
  - 已实现 `storage/glossary_store.py`（JSON 原子写盘）：按作品隔离读写术语表与默认命名策略，支持新建/切换/删除作品、表格编辑、「一键添加日文原名锁定」与批量导入导出。
  - 已实现 `storage/history_store.py`（SQLite `TRUNCATE` 模式兼容 Drive FUSE）：保存元数据与逐段双语对照，支持按记录回载（含多章节映射同步）、单条删除、一键清空全部历史（含 `VACUUM` 物理擦除）及「无痕模式（本次不落盘）」。
- [x] **Step 5 — 开发多编码 `.txt` / `.epub` 解析器与整书异步翻译调度**
  - 已实现 `core/book_io.py`：`.txt` 自动探测 `UTF-8 / UTF-8-SIG / CP932 (Shift_JIS) / EUC-JP / UTF-16 / UTF-32 / ISO-2022-JP` 并按章切分；`.epub` 按 `spine` 顺序提取正文并剔除 `<rt>` 振假名干扰，导出时保留嵌套容器、插图、CSS 与双语原文振假名。
  - 已实现 `core/book_pipeline.py`：后台按章推进、逐章即时落盘、中途安全取消保留已译章节、无痕临时目录隔离，以及**纯中文 `.txt`**、**中日双语 `.txt`**、**保排版纯中文 `.epub`**、**保排版中日双语 `.epub`** 四格式导出。
- [x] **Step 6 — 构建正式版多标签页 Gradio 工作台、启动入口与全套自动化单测**
  - 已实现 `ui/app.py`：集成「快翻 & 双语逐段精修」「整书异步翻译」「作品术语库」「历史记录」「运行健康与原始日志」五大标签页（兼容 Gradio 4.44+ / 5.x `allowed_paths` 与 `type="array"`）。
  - 已生成正式版启动入口 `acgn_colab_pro.ipynb`（支持可选挂载 Google Drive 及从当前目录 / Drive 目录 / Git 仓库一键加载运行，并支持 `colab` / `mock` 双后端）。
  - 已完成并跑通 `tests/` 下全套 19 项单元与集成测试（`pytest` 与 `python3 -m unittest discover -s tests -v` 双兼容）。

---

## 四、文档同步与后续待办跟踪（Follow-up）

- [x] **README Cell 参数文档补充**：已于 `README.md` 补充正式版 `acgn_colab_pro.ipynb` 全部 9 项 Cell 1 表单参数说明、Cell 2 项目路径探测优先级、与轻量版 `acgn_colab_demo.ipynb` 的参数对照及参数变更后的重跑规则。
- [x] **`acgn_colab_pro.ipynb` 挂载开关精简**：已移除 Cell 1 表单中的 `MOUNT_GOOGLE_DRIVE` 开关，Cell 2 在 Colab 环境（`/content` 存在）下默认尝试挂载 Google Drive（失败自动回退 `./.acgn_data/`），并同步更新 `README.md` 与 `HANDOFF.md`。
