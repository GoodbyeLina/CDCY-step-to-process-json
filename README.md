# CDCY-step-to-process-json

读取 STEP 文件，提取几何与加工特征，输出供 AI 推导加工工艺的结构化 JSON。项目范围为数据提取与输出；工艺推导和刀路生成由下游系统负责。

当前已有 Analysis Situs 候选面识别验证脚本，尚未实现完整加工特征及尺寸 JSON 提取。

```powershell
./code/analysis_situs_probe.ps1 -InputPath '你的模型.step'
```

默认使用 `F:\Program Files\ASitus\asiExe.exe`，其他安装位置可传入 `-Executable`。输出集中在 `work/runs/analysis-situs/current/`，重复运行覆盖 `result.json` 和 `probe.log`。JSON 中的面数不是独立加工特征数量。

本工作区采用固定目录，优先更新已有文件，避免每次编程或运行产生一套新文件。开发时遵守 [AGENTS.md](AGENTS.md)。

| 目录 | 存放内容 |
| --- | --- |
| `code/` | 维护中的源代码、配置和必要测试 |
| `data/raw/` | 原始模型、图纸和输入资料，保持原样 |
| `data/output/` | 按零件或任务组织的当前有效结果 |
| `work/` | 环境、缓存和运行中间产物 |
| `work/tmp/` | 一次性调试文件，用完清理 |
| `work/runs/<任务名>/current/` | 必要的当前运行证据，重复运行覆盖 |
| `tools/` | 可复用工具和第三方工具 |
| `references/` | 外部资料与论文 |
| `docs/` | 长期维护的说明和设计 |
| `deliverables/` | 当前正式交付成果 |

默认只保留当前结果；需要历史对比时再明确保留。日志、截图、调试 JSON 不默认批量导出。现有环境和历史文件须确认用途后再清理。

技术路线试验采用“基线提交 → 独立试验分支 → 验证 → 合并或回滚”。试验输出与稳定结果分开，失败原因集中记录在 `docs/技术路线记录.md`。Git 不会自动恢复环境、数据库和外部软件状态，这些变更必须另有恢复方法。
