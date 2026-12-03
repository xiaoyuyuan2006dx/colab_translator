# Project Handoff

- **Updated**: 2026-12-03 16:15
- **Branch / Git**: `main` 与 `test` 同步对齐（`test` 保留供后续实验开发）；所有文档与目录已清理就绪
- **Status**: `Production Ready (Merged to main; 23+ Offline Tests Passed)`

## 1. 项目定位与当前阶段
- **项目定位**：`TaroColabTrans` — 面向 Google Colab T4 与本地离线 Mock 模式的日译中 ACGN / 百合同人私密翻译工作台。
- **当前阶段**：正式版五标签页工作台、UI 重构与防卡顿后台遥测、Sakura 防漏译优化、ASCII 占位符人名保护、20 分钟硬倒计时看门狗及单 ipynb 自动拉取/检查更新均已完成并在 Colab 实测通过，已合并至 `main`（保留 `test` 分支），双 README 文档体系（`README.md` 速读 + `docs/USAGE.md` 详述）已落盘。

## 2. 关键文件入口
- **Colab 入口**：`acgn_colab_pro.ipynb`（主力正式版，默认分支 `main`，含 `CHECK_AND_UPDATE`）、`acgn_colab_demo.ipynb`（最简单单文件体验版）。
- **文档**：`README.md`（速读展示与更新日志）、`docs/USAGE.md`（完整参数与用法指南）。
- **核心模块**：`core/`、`clients/`、`storage/`、`health/`、`ui/`、`tests/`。

## 3. 关键约束与红线
- **隐私红线**：`share=False` 严禁公网穿透，仅绑定 `127.0.0.1`；日志严禁记录原文、译文或术语正文；无痕模式拦截历史与存储写入。
- **Sakura 与命名铁律**：保持 `SAKURA_SYSTEM_PROMPT` 与官方触发句不变；`parallel` 模式不注入裸日文前文；默认 `frequency_penalty=0.0`（重试 `0.32`）；优先级 `临时补充 > 作品术语库 > 策略自动锁定 > 模型默认`；后处理不做繁简转换。
- **Gradio 4/5 与 UI 规范**：后台线程采集遥测（0ms 内存读取）、`gr.Timer` 去重、`acgn-meta-line` 静态禁纵向滚动、定宽 `168px` 标签栏无位移、运行时 `gr.SelectData` 注解与 `NO_PROXY` 本地回环注入。
