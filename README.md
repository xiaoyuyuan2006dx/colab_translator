# TaroColabTrans — 纯 Colab 日译中 ACGN / 同人私密翻译工作台

面向日文轻小说、Pixiv 与百合同人阅读的日译中翻译工作台，在 **Colab 运行时内推理，提供浏览器界面和应用无痕模式**。基于 **Google Colab T4 GPU** 与预编译 CUDA `llama-server`，通过单个 Notebook 完成环境启动。使用 Colab 推理时无需读者本地独显；启动时间和资源可用性取决于运行时，译文与拒答行为取决于模型、配置和输入。

> 📖 完整参数详解、五标签页操作细则、术语表/占位符机制与本地调试指南，请参阅 **[详细使用文档 (`docs/USAGE.md`)](./docs/USAGE.md)**。
> 🚀 Colab Tesla T4 配置实测、样本范围与基于官方资料的功能矩阵，请参阅 **[实测基准与功能对比 (`docs/BENCHMARK_AND_COMPARISON.md`)](./docs/BENCHMARK_AND_COMPARISON.md)**。

![Tesla T4 本轮配置翻译吞吐](./docs/assets/benchmark_throughput.png)

---

## 最新更新（2026-12）

- **单文件自动拉取与检查更新**：[`acgn_colab_pro.ipynb`](./acgn_colab_pro.ipynb) Cell 1 内置默认仓库与 `CHECK_AND_UPDATE` 开关，只需单独下载 `.ipynb` 到 Colab 运行即可自动拉取/更新最新代码并清理模块缓存。
- **Sakura 防漏译 & 人名原称呼强保护**：
  - `parallel` 并发模式移除非原生前文块、恢复 Sakura v1.0 官方提示词结构、`frequency_penalty=0.0`（复读 QC 重试时自动启用 `0.32` 兜底）、默认分段下调至 `380` 字，以降低整书漏译风险；
  - 新增**全文词干跨段传播 + ASCII 占位符语义屏蔽**，有效防止 `ことね`、`手毬`、`まりちゃん` 等日文原名与敬称被误译。
- **UI 全面重构与流畅度优化**：
  - 全宽工作台 + 吸顶顶栏 + 浅色/中性炭黑暗色主题切换 + 修复 Chrome 风格无痕图标显示；
  - 五标签栏改为 `168px` 定宽槽位（切换零位移），进度/状态条改为静态单行防滚动容器；
  - 遥测采集迁至独立后台线程（内存快照）+ `5s` 去重轮询 + 流式心跳节流，以减少前台查询和重复渲染。
- **导出与安全看门狗升级**：
  - 双语 `.txt` 日文与中文块之间增加 1 个空行，全格式统一命名为 `{书名}_{模型}_CN` / `{书名}_{模型}_CNJP`，支持浏览器内存 Blob 直链下载（绕开代理断流）；
  - 看门狗升级为 **20 分钟硬运行时倒计时**（Colab 模式下分钟级展示，到期自动 `unassign()` 释放 GPU；本地 Mock 模式自动隐藏）。

---

## 3 步极速上手（Google Colab）

1. **下载入口文件**：只需单独下载仓库中的 [`acgn_colab_pro.ipynb`](./acgn_colab_pro.ipynb)（无需手动下载其他代码文件）。
2. **上传并选 GPU**：在 Google Colab 打开该 Notebook，顶部菜单选择 **代码执行程序 → 更改运行时类型 → T4 GPU**。
3. **依次运行 Cell 1 → Cell 2 → Cell 3**：
   - **Cell 1**：选择模型档位（默认 `sakura-7b`）与命名策略，自动拉取/检查更新代码；
   - **Cell 2**：挂载 Google Drive（可选，未挂载自动回退本地）、拉取权重并启动 GPU 推理引擎；
   - **Cell 3**：点击生成的蓝色按钮，在当前 Google 账号专属私密新标签页打开五标签页工作台。

> [!TIP]
> **译前强烈建议先点一次「🔍 扫描人名」**：贴入日文正文（或上传 `.txt`/`.epub` 原书）后，先展开侧栏「临时补充术语」点击 **「🔍 扫描人名」** 自动检测候选人名与称呼（随手删掉误检或改译名）再开始翻译，人名一致性与结巴称呼防误译效果会更好。

---

## 两个入口 Notebook 对比

| 入口文件 | 定位与适用场景 |
| :--- | :--- |
| **[`acgn_colab_pro.ipynb`](./acgn_colab_pro.ipynb)**（**推荐主力版**） | 完整五标签页工作台：快翻双语逐段精修、`.txt`/`.epub` 整书异步翻译与双通道导出、作品术语库、历史库、无痕模式与自动更新。 |
| **[`acgn_colab_demo.ipynb`](./acgn_colab_demo.ipynb)**（**最简单体验版**） | 阶段一单文件零依赖极简快翻台，适合想先花 1 分钟体验最简单翻译流程的用户。 |

---

## 内置模型档位一览

| 档位 ID | 定位 | 默认并发 / 上下文 |
| :--- | :--- | :--- |
| `sakura-7b`（默认） | 均衡主力档，原生支持 `[Glossary]` | `8 并发 / 12288` |
| `murasaki-4b` | 极速响应档，ACGN 轻小说特化 | `10 并发 / 15360` |
| `sakura-14b` | 高文笔精翻档（T4 16GB 下显存占用较高） | `6 并发 / 9216` |
| `hymt-1.8b` | 轻量通用翻译对照档 | `8 并发 / 12288` |

---

## 快速本地离线预览（零 GPU）

```bash
# 运行全套离线单元测试
python3 -m unittest discover -s tests -v

# 纯 CPU 人名保护基准（含密集称呼、大术语表和长段压力样例）
python3 scripts/benchmark_name_protection.py --repeats 20

# 会话工作流基准（离线心跳表格与连续手动编辑）
python3 scripts/benchmark_session_workflow.py --rows 1000 --events 50 --edits 40 --repeats 5

# 启动本地 Mock 模式预览完整五标签页 UI
uv run --offline --with "gradio>=4.44,<6" python -m ui.app --mock --port 7860
```

人名保护 Review 修复的本机前后对比见 [`docs/assets/name_protection_review_benchmark.json`](./docs/assets/name_protection_review_benchmark.json)；该基准不包含 GPU 模型推理。

合流前机械精简的等价检查与前后 CPU 基准见 [`docs/assets/slimming_benchmark.json`](./docs/assets/slimming_benchmark.json)。CSS/JS 已原样移至 `ui/assets.py`，原 `ui.app` 常量入口保持兼容。

会话表格/登记缓存及阶段计时的验证见 [`docs/assets/session_workflow_benchmark.json`](./docs/assets/session_workflow_benchmark.json)。缓存只存在于当前 Controller 的当前会话内存中；新请求、清空和历史回载会重建缓存，原文、作品、完整术语条目或策略变化会使登记缓存失效。表格检查全部显示字段并返回副本，原地编辑同样触发刷新。

`TIMING` 日志只包含固定阶段的毫秒耗时和数值计数：预处理、登记扫描、并发信号量排队、完整推理请求、QC、重试、后处理、服务端 UI/表格、持久化和导出。`retry_ms` 包含第二次推理及 QC，`ui_ms` 包含表格处理，两者与细分阶段有重叠，不能简单相加；`inference_ms` 不是纯 GPU 计算耗时。心跳的 UI/表格耗时在结束时汇总，避免逐心跳增加日志负担；缓存键、原文、译文、术语及文件名不写入这些日志。已有 `elapsed_sec` 口径保持不变。

更多详细参数说明、五标签页操作与原理，请阅读 👉 **[详细使用文档 (`docs/USAGE.md`)](./docs/USAGE.md)**。
