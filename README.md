# TaroColabTrans — 纯 Colab 日译中 ACGN / 同人私密翻译工作台

专为阅读日文轻小说、Pixiv 与百合同人打造的 **零本地算力、无审查、私密部署** 日译中翻译工作台。基于 **Google Colab T4 GPU** 与预编译 CUDA `llama-server`，**只需下载单个 Notebook 上传到 Colab 即可开箱使用**。

> 📖 完整参数详解、五标签页操作细则、术语表/占位符机制与本地调试指南，请参阅 **[详细使用文档 (`docs/USAGE.md`)](./docs/USAGE.md)**。
> 🚀 Colab Tesla T4 三档实测榜单（`17.3s`–`51.9s` / 全线 `0%` 重试）与市面主流方案对比，请参阅 **[实测基准与竞品横评 (`docs/BENCHMARK_AND_COMPARISON.md`)](./docs/BENCHMARK_AND_COMPARISON.md)**。

![Tesla T4 翻译吞吐与提速实测](./docs/assets/benchmark_throughput.png)

---

## 最新更新（2026-12）

- **单文件自动拉取与检查更新**：[`acgn_colab_pro.ipynb`](./acgn_colab_pro.ipynb) Cell 1 内置默认仓库与 `CHECK_AND_UPDATE` 开关，只需单独下载 `.ipynb` 到 Colab 运行即可自动拉取/更新最新代码并清理模块缓存。
- **Sakura 防漏译 & 人名原称呼强保护**：
  - `parallel` 并发模式彻底移除非原生前文块、恢复 Sakura v1.0 官方提示词结构、`frequency_penalty=0.0`（复读 QC 重试时自动启用 `0.32` 兜底）、默认分段下调至 `380` 字，解决整书漏译问题；
  - 新增**全文词干跨段传播 + ASCII 占位符语义屏蔽**，有效防止 `ことね`、`手毬`、`まりちゃん` 等日文原名与敬称被误译。
- **UI 全面重构与流畅度优化**：
  - 全宽工作台 + 吸顶顶栏 + 浅色/中性炭黑暗色主题切换 + 修复 Chrome 风格无痕图标显示；
  - 五标签栏改为 `168px` 定宽槽位（切换零位移），进度/状态条改为静态单行防滚动容器；
  - 遥测采集迁至独立后台线程（0ms 内存快照）+ `5s` 去重轮询 + 流式心跳节流，消除监视行与翻译卡顿。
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

# 启动本地 Mock 模式预览完整五标签页 UI
uv run --offline --with "gradio>=4.44,<6" python -m ui.app --mock --port 7860
```

人名保护 Review 修复的本机前后对比见 [`docs/assets/name_protection_review_benchmark.json`](./docs/assets/name_protection_review_benchmark.json)；该基准不包含 GPU 模型推理。

更多详细参数说明、五标签页操作与原理，请阅读 👉 **[详细使用文档 (`docs/USAGE.md`)](./docs/USAGE.md)**。
