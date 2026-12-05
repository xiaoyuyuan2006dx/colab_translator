# TaroColabTrans 详细使用文档

> 返回速读主页：[`README.md`](../README.md)

本文档详细介绍 **TaroColabTrans** 的 Colab 表单参数、五标签页工作台用法、人名原称呼保护机制、整书双通道导出、看门狗策略与本地 Mock 调试方式。

---

## 1. `acgn_colab_pro.ipynb` Cell 1 参数全解

正式版包含 3 个 Cell（`Cell 1 参数表单与自动更新` → `Cell 2 挂载与启动推理引擎` → `Cell 3 打开私密工作台`），所有可调参数均集中在 **Cell 1**：

| 参数名 | 默认值 | 可选值 / 类型 | 说明 |
| :--- | :--- | :--- | :--- |
| `MODEL_TIER` | `"sakura-7b"` | `murasaki-4b` / `sakura-7b` / `sakura-14b` / `hymt-1.8b` | GGUF 模型档位。日常推荐 `sakura-7b`；极速选 `murasaki-4b`；高文笔选 `sakura-14b`；通用对照选 `hymt-1.8b`。 |
| `DEFAULT_NAMING_POLICY` | `"keep_jp_names_and_honorifics"` | `keep_jp_names_and_honorifics` / `keep_jp_names_only` / `zh_localized` | 默认人名与称谓策略：<br>• `keep_jp_names_and_honorifics`：同时保留日文人名与 `さん/ちゃん/先輩/お姉さま` 等原称呼<br>• `keep_jp_names_only`：保留日文人名，称谓按中文轻小说习惯汉化<br>• `zh_localized`：常规中文汉化 |
| `BACKEND_MODE` | `"colab"` | `colab` / `mock` | `colab` 启动真实 GPU `llama-server`；`mock` 为零 GPU 离线模拟后端，仅用于 UI 调试。 |
| `GIT_REPO_URL` | 官方仓库地址 | Git URL | 当本地与 Drive 均无项目目录时，Cell 1 自动 `git clone --depth 1` 拉取代码。 |
| `GIT_BRANCH` | `"main"` | 分支名 | 指定拉取与检查更新的目标分支（正式使用保持 `main`，尝鲜测试可填 `test`）。 |
| `CHECK_AND_UPDATE` | `True` | 布尔勾选框 | 勾选后每次运行 Cell 1 自动 `git fetch` 比对远端版本，有更新则自动拉齐并清理 Python 模块缓存，免重启内核直接生效。 |
| `PROJECT_ROOT_DIR` | `""` | 字符串路径 | 可选手动指定已有项目目录；留空时自动按 `当前目录 → /content/colab_translator → Drive 常见路径` 探测，均未命中则自动克隆。 |
| `UI_DISPLAY_MODE` | `"window"` | `window` / `iframe` / `window_legacy` | • `window`（默认）：通过 `google.colab.kernel.proxyPort` 在当前账号专属新标签页打开<br>• `iframe`：内嵌在 Cell 3 输出区（弹窗受限时兜底）<br>• `window_legacy`：旧版窗口兼容入口 |
| `IDLE_SHUTDOWN_MINUTES` | `20` | 整数（分钟，下限 `5`） | Colab 后台硬运行时倒计时上限。达到设定分钟数后自动终止 `llama-server` 并调用 `google.colab.runtime.unassign()` 释放 GPU，防止忘记关机浪费算力。 |
| `WEB_UI_PORT` | `7860` | `1024–65535` | Gradio 本地回环端口（强制绑定 `127.0.0.1`、`share=False`）。内部 `llama-server` 默认使用 `18080` 并自动避让冲突。 |
| `DEFAULT_CHUNK_CHARS` | `380` | `150–1500` | 单段切分目标上限字数。对话密集的轻小说推荐 `350–400` 字/段，兼顾吞吐与防漏译忠实度。 |

### 修改参数后的重跑规则
- **拉取新版本代码**：保持勾选 `CHECK_AND_UPDATE`，直接重跑 **Cell 1 → Cell 2 → Cell 3**。
- **切换模型档位 / 分段长度 / 看门狗时长**：修改 Cell 1 后重跑 **Cell 1 → Cell 2 → Cell 3**（Cell 2 会自动回收旧 `llama-server` 与显存）。
- **仅切换打开方式（`window` ↔ `iframe`）**：修改 `UI_DISPLAY_MODE` 后重跑 **Cell 1 → Cell 3** 即可，无需重新装载模型。

---

## 2. 五标签页工作台使用说明

### 顶部全局栏与遥测条
- **作品切换下拉框**：一键切换当前生效的作品术语库与默认命名策略。
- **无痕模式图标按钮（琥珀高亮）**：开启后跳过 SQLite 历史写入，并拦截“转存云盘/本地目录”导出（仍可使用纯内存浏览器直链下载）。
- **浅色 / 暗色主题切换（`☾` / `☀`）**：自动记忆在浏览器 `localStorage`。
- **遥测状态条**：后台独立线程每 `5s` 异步采集 `/metrics` 与 `nvidia-smi` 写入内存快照，显示模型档位、进程状态、显存占用、活跃槽位/累计生成 token 及 Colab 硬倒计时（Mock 模式自动隐藏倒计时）。

### Tab 1：⚡ 快翻 & 双语精修
- **译前推荐动作**：贴入日文原文后，建议先展开右侧栏 **「＋ 临时补充术语（高于作品库）」** 点击 **「🔍 扫描人名」**，自动检测文中 `#tag` 人名、敬称称呼与高频片假名并填入术语框；快速删掉个别误检或修改中间列译名后，再点击「🚀 开始翻译」，能显著提升人名、昵称呼语及结巴变体（如 `こ、こと、ちゃん`）的翻译准确度。
- 支持 `parallel（极速并发）` 与 `serial（串行精翻）` 两种调度模式。
- 勾选「规范中文引号「」→“”」与「百合同人“他”字误译告警」（仅提示，不篡改原文）。
- 翻译完成后，可在下方「双语逐段总览」点击任意段落：
  - 右侧支持直接手动修订中文并「💾 保存精修」；
  - 或展开采样参数单独调整 `Temperature` / `Frequency Penalty` / 单段补充术语，点击「🎯 独立重翻」，自动同步回全文与 SQLite 历史库。

### Tab 2：📚 整书异步翻译
- 支持上传 `.txt`（自动识别 `UTF-8 / UTF-8-SIG / Shift_JIS(CP932) / EUC-JP / UTF-16`）与 `.epub`（按 spine 顺序解析并自动剥离 `<rt>` 振假名干扰，保留原书 CSS 与插图）。
- **整书译前建议**：上传原书并勾选待翻章节后，先展开左侧 **「⚙️ 整书翻译参数与临时术语」** 点击 **「🔍 扫描人名」**，程序会扫描所选章节（未勾选则扫全书）并自动提取候选角色名与称呼；人工确认/微调后再「▶️ 启动整书翻译」，长篇整书的人名稳定性最佳。
- 支持全选/清空或按章节勾选翻译范围，支持中途「⏹️ 安全取消」（已完成章节完整保留）。
- **四格式双通道导出**：
  - 格式：纯中文 `.epub`、中日双语 `.epub`、纯中文 `.txt`、中日双语 `.txt`（双语 `.txt` 在日语块与中文块之间自动加 1 个空行）。
  - 统一命名：`{原文件名}_{模型档位}_CN.{ext}` 或 `{原文件名}_{模型档位}_CNJP.{ext}`。
  - 通道：**浏览器直链下载**（纯内存 Blob 推送 + 兜底按钮，绕开 Colab 代理 `/file=` 断流，无痕模式可用）或 **转存云盘 / 本地目录**。

### Tab 3：📖 作品术语库
- 按作品隔离管理术语表，支持表格内双击直接编辑、单条增删与批量 `原文=译文=备注` 导入导出。
- **🔒 一键日文原名锁定**：粘贴高频角色名（每行一个或顿号分隔），批量生成 `原名=原名` 锁定词条。
- 优先级铁律：**临时补充术语 > 作品术语库 > UI 命名策略自动锁定 > 模型默认译法**。

### Tab 4：🗂️ 历史记录
- 自动记录快翻与整书任务（持久化至 `/content/drive/MyDrive/ACGN_Translator/`，未挂载 Drive 时回退 `./.acgn_data/`）。
- 支持一键将历史任务回载到 Tab 1 继续逐段精修，支持单条删除或「一键清空全部历史（执行 SQLite `VACUUM` 物理擦除）」。

### Tab 5：🩺 运行健康与日志
- 查看运行环境概览、结构化事件日志（隐私红线：严禁写入任何日文原文、中文译文或术语正文）以及 `llama-server` 原始日志尾部。

---

## 3. 人名保留与防漏译机制

1. **Sakura v1.0 提示词与解码保护**：
   - `SAKURA_SYSTEM_PROMPT` 与官方 user 触发句严格保持原貌；
   - `parallel` 并发模式不注入非原生前文块，`serial` 模式采用官方 `user → assistant → user` 多轮历史；
   - 默认 `frequency_penalty = 0.0`（消除长段后半句吞高频词），仅在触发复读 QC 重试时自动启用 `retry_frequency_penalty = 0.32`。
2. **文档人名登记表、有界结巴对齐与译前扫描协同**：
   - 全文/全章预扫描建立只读「文档人名登记表」，把已知角色全称（如 `ことちゃん`）与安全裸词干、呼语触发词干解耦——既能保护跨段呼语与结巴变体（如 `こ、こと、ちゃん`、`ことちゃ、ちゃん`），又不会误伤 `わたしのこと` 等日常名词；
   - 对锁定的原名与明确人名采用区间仲裁 + `Nxx` 占位符屏蔽 + 单趟计数校验还原，译前配合 **「🔍 扫描人名」** 预先补齐无敬称角色名或标注读音（如 `美鈴先輩=美鈴先輩=reading:みすず`）与类型（`kind:person`），可将整篇错译率压至最低。

---

## 4. 最简单体验版：`acgn_colab_demo.ipynb`

如果只想快速试跑单段文本翻译、不需要整书导出与作品术语库，可直接上传 [`acgn_colab_demo.ipynb`](../acgn_colab_demo.ipynb) 到 Colab T4 运行。该文件为阶段一单文件独立版，零外部目录依赖。

---

## 5. 目录结构与本地开发调试

```text
colab_translator/
├── acgn_colab_pro.ipynb      # 正式版 Colab 入口（单文件下载即可自动拉取/更新）
├── acgn_colab_demo.ipynb     # 阶段一单文件最简体验版
├── core/                     # 配置、分块与人名锁定、提示词、质检、书籍解析与整书调度
├── clients/                  # LlamaServerClient (SSE) & MockInferenceClient
├── storage/                  # Drive/本地路径解析、作品术语库、SQLite 历史库
├── health/                   # CUDA/GGUF 冷启动引导、后台遥测、20m 硬倒计时看门狗
├── ui/                       # TaroColabTrans 五标签页 Gradio 工作台与控制器
├── docs/USAGE.md             # 本文档（详细使用指南）
└── tests/                    # 全套离线单元测试
```

```bash
# 运行全部离线单元测试
python3 -m unittest discover -s tests -v

# 启动本地离线 Mock 工作台（零 GPU 消耗）
uv run --offline --with "gradio>=4.44,<6" python -m ui.app --mock --port 7860
```
