# ACGN / 同人小说纯 Colab 日译中私密翻译工具

专为阅读 Pixiv 轻小说 / 百合同人而构建的**极简、无审查、零本地算力开销**日译中私密翻译工作台。

## 为什么做这个？

看 Pixiv 同人小说啃不动生肉，试过一圈主流商业大模型，结果常因审核误伤被拒答或中途打断；现有开源翻译工程往往部署偏重。既然手头有 **Google Colab Pro**，直接依托云端 **T4 GPU** 随用随开、用完自动释放，彻底省去云服务器、域名与内网穿透折腾。

## 核心特性

- **省钱零本地负担**：依托 Colab T4 GPU + `hf_transfer` 高速拉取 GGUF 权重 + 官方预编译 CUDA 版 `llama-server`（自动配套 `cudart` 运行库），并发翻 3,000 字仅需数秒。
- **日文原名与敬称精准保留**：支持 `keep_jp_names_and_honorifics`（保留日文原名与 `さん/ちゃん/先輩/お姉さま` 等称呼）、`keep_jp_names_only`（仅保留日文人名）、`zh_localized`（常规汉化）三档策略，严格遵循 **`手动/作品术语表 > 策略自动锁定 > 模型默认`**，并内置假名遮罩防误杀与百合同人“他”字误译只读告警。
- **双语逐段对照精修 & 整书异步翻译**：
  - **快翻精修**：流式实时回显，支持点选任意分段独立调节 `temperature` / `frequency_penalty` / 补充术语重翻或手动修订，并自动同步全文与历史记录。
  - **整书模式**：自动识别 `UTF-8 / Shift_JIS (CP932) / EUC-JP / UTF-16` `.txt` 与标准 `.epub`（自动剥离 `<rt>` 振假名干扰），支持按章节范围勾选、中途安全取消（已译章节即时落盘不丢），支持导出**纯中文 `.txt`**、**中日双语 `.txt`** 及**保留原书排版的纯中文 / 中日双语 `.epub`**。
- **Google Drive 持久化与隐私红线**：
  - 自动持久化至 `/content/drive/MyDrive/ACGN_Translator/`（未挂载时自动回退 `./.acgn_data/`），支持按作品隔离术语库、「一键批量添加日文原名锁定」、**无痕模式（本次完全不落盘）**及历史记录 `VACUUM` 物理擦除。
  - 严格仅通过 Colab 官方 `proxyPort` 私密代理在独立新标签页打开（强制 `share=False` 零公网暴露）；应用日志全程零原文/译文/术语落盘；连续空闲 **2 小时**无真实推理自动调用 `unassign()` 释放 GPU。

## 两个版本入口按需选择

| 入口 Notebook | 适用场景 |
| :--- | :--- |
| [`acgn_colab_pro.ipynb`](./acgn_colab_pro.ipynb)（**推荐主力版**） | 完整五标签页工作台：双语逐段精修重翻、`.txt`/`.epub` 整书异步翻译与保排版导出、作品术语库、Drive/SQLite 历史库与无痕模式 |
| [`acgn_colab_demo.ipynb`](./acgn_colab_demo.ipynb)（阶段一轻量单文件版） | 零外部目录依赖的单文件极简快翻台，上传单个 `.ipynb` 即可独立运行 |

## 内置 4 档模型一键切换

| 档位 ID | 定位 | 并发 / 上下文（默认） |
| :--- | :--- | :--- |
| `sakura-7b`（默认） | 均衡主力档，原生支持 `[Glossary]` 术语表 | `parallel=6`, `ctx=12288` |
| `murasaki-4b` | 极速档，ACGN 特化、响应最快 | `parallel=6`, `ctx=12288` |
| `sakura-14b` | 高文笔精翻档（T4 16GB 下显存占用较高） | `parallel=4`, `ctx=8192` |
| `hymt-1.8b` | 轻量通用翻译对照档 | `parallel=6`, `ctx=12288` |

## 使用方式

### 1. Google Colab Pro 运行（正式版）
1. 将本仓库放入 Google Drive（如 `/content/drive/MyDrive/colab_translator`）或在 Cell 1 填入 `GIT_REPO_URL`，在 Colab 打开 [`acgn_colab_pro.ipynb`](./acgn_colab_pro.ipynb) 并选择 **T4 GPU**。
2. 在 **Cell 1** 配置模型档位、命名策略与加载方式，依次执行 **Cell 1 → Cell 2 → Cell 3**。
3. 点击 **Cell 3** 生成的私密蓝色按钮，在独立新标签页中使用五标签页工作台。

---

## Cell 参数详解与运行注意事项

### 正式版 `acgn_colab_pro.ipynb` — Cell 1 参数表单全解

> 正式版共包含 3 个 Cell（`Cell 1 参数表单` → `Cell 2 初始化与推理服务` → `Cell 3 启动网页 UI`），所有核心可调参数均集中在 **Cell 1**。

| 参数名 | 默认值 | 可选值 / 类型 | 保护范围与详细说明 |
| :--- | :--- | :--- | :--- |
| `MODEL_TIER` | `"sakura-7b"` | `murasaki-4b` / `sakura-7b` / `sakura-14b` / `hymt-1.8b` | 选择加载的 GGUF 模型档位。日常推荐 `sakura-7b`；追求极致响应选 `murasaki-4b`；长难句精翻可选 `sakura-14b`；通用译文对照选 `hymt-1.8b`。 |
| `DEFAULT_NAMING_POLICY` | `"keep_jp_names_and_honorifics"` | `keep_jp_names_and_honorifics` / `keep_jp_names_only` / `zh_localized` | 设置新建作品或快翻时的**默认人名与称呼策略**：<br>• `keep_jp_names_and_honorifics`：同时保留日文人名与 `さん/ちゃん/先輩/お姉さま` 等敬称<br>• `keep_jp_names_only`：仅保留日文人名，称谓按轻小说习惯汉化<br>• `zh_localized`：人名与称谓均常规汉化 |
| `BACKEND_MODE` | `"colab"` | `colab` / `mock` | 推理后端模式：<br>• `colab`：拉取预编译 CUDA `llama-server` 与 GGUF 权重进行真实 GPU 推理<br>• `mock`：离线确定性模拟后端（不下载模型、不占用 GPU），仅用于界面联调与功能演练 |
| `PROJECT_ROOT_DIR` | `""` | 字符串路径 | 手动指定包含 `core/`、`clients/`、`storage/`、`health/`、`ui/` 的仓库根目录（例如 `/content/drive/MyDrive/my_repo`）。**留空时按默认优先级自动探测**（详见下方 Cell 2 查找顺序）。 |
| `GIT_REPO_URL` | `""` | Git 仓库 URL | 当本地与 Google Drive 均未找到完整项目目录时，Cell 2 将自动执行 `git clone --depth 1 <GIT_REPO_URL> /content/colab_translator` 拉取代码；若仓库已放在 Drive 中，此项留空即可。 |
| `UI_DISPLAY_MODE` | `"window"` | `window` / `iframe` / `window_legacy` | Web UI 打开方式：<br>• `window`（默认）：通过 `google.colab.kernel.proxyPort` 生成当前登录 Google 账号专属鉴权新标签页按钮与弹窗，绕开旧版 ServiceWorker 拦截<br>• `iframe`：使用 `serve_kernel_port_as_iframe` 内嵌在 Cell 3 输出框内（极端浏览器安全策略拦截弹窗时作兜底）<br>• `window_legacy`：调用旧版 `serve_kernel_port_as_window`（仅兼容对照） |
| `IDLE_SHUTDOWN_MINUTES` | `120` | 整数（分钟） | 后台看门狗空闲自动释放 GPU 阈值（最小下限保护为 `5` 分钟）。仅依据 `/metrics` 真实推理活动重置计时，连续空闲超时后自动停止服务并调用 `google.colab.runtime.unassign()` 释放算力计费。 |
| `WEB_UI_PORT` | `7860` | 整数（`1024–65535`） | Gradio 本地监听端口（强制仅绑定 `127.0.0.1`、`share=False`）。内部 `llama-server` 默认使用 `18080`（若 `WEB_UI_PORT` 设为 `18080` 则自动避让为 `18081`），且启动时若端口被占用会自动顺延寻找空闲端口。 |
| `DEFAULT_CHUNK_CHARS` | `500` | 整数（`150–1500`） | 默认单段切分上限字数。超限会自动下探或上收至边界内；快翻按自然段与日文闭合引号/句末边界切分，保持在目标字数附近，兼顾 T4 并发吞吐与上下文连贯性。 |

#### Cell 2 项目目录自动定位顺序
当 `PROJECT_ROOT_DIR` 留空或无效时，Cell 2 会按以下顺序依次查找包含完整 5 个模块的目录，**全部未命中才会尝试使用 `GIT_REPO_URL` 克隆**：
1. `PROJECT_ROOT_DIR`（若已填写）
2. 当前工作目录（`Path.cwd()`）
3. `/content/colab_translator`
4. `/content/drive/MyDrive/colab_translator`
5. `/content/drive/MyDrive/ACGN_Translator/colab_translator`

---

### 轻量单文件版 `acgn_colab_demo.ipynb` — Cell 1 参数对照
轻量版无需仓库目录与 Drive 挂载，Cell 1 仅保留 5 个核心参数：
- `MODEL_TIER`（默认 `sakura-7b`）
- `UI_DISPLAY_MODE`（默认 `window`）
- `IDLE_SHUTDOWN_MINUTES`（默认 `120`）
- `WEB_UI_PORT`（默认 `7860`）
- `DEFAULT_CHUNK_CHARS`（默认 `500`）

---

### 修改参数后的重跑规则（Cell 1 / 2 / 3）
- **切换模型档位、后端模式或分段字数**：修改 **Cell 1** 后，需重新执行 **Cell 1 → Cell 2 → Cell 3**。Cell 2 会自动终止旧的 `llama-server` 进程与旧看门狗，释放显存后再加载新模型。
- **仅切换页面打开方式（如 `window` ↔ `iframe`）**：修改 **Cell 1** 的 `UI_DISPLAY_MODE` 后，仅重跑 **Cell 1** 与 **Cell 3** 即可，无需重新下载或装载模型。
- **未运行 Cell 1 直接跑 Cell 2**：Cell 2 内置了全部参数的默认兜底值，但仍建议每次调整表单后显式运行 Cell 1。

---

### 2. 本地离线联调与自动化测试（零 GPU 消耗）
```bash
# 运行全套离线单元与集成测试（兼容 unittest 与 pytest）
python3 -m unittest discover -s tests -v

# 本地离线 Mock 模式启动完整五标签页 UI（需本地装有 gradio）
python3 -m ui.app --mock --port 7860
```

详细模块设计与工程基线见 [`PHASE2_TASKLIST.md`](./PHASE2_TASKLIST.md)，项目交接状态见 [`HANDOFF.md`](./HANDOFF.md)。
