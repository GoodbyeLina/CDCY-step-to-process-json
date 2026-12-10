# CDCY-step-to-process-json

读取 STEP 文件，提取几何与加工特征，输出供 AI 推导加工工艺的结构化 JSON。项目范围为数据提取与输出；工艺推导和刀路生成由下游系统负责。

当前支持 OCCT 几何尺寸与语义 PMI 提取、Analysis Situs 候选面识别，以及基于几何验证的孔和长圆槽分组。程序不调用 AI。

使用现有 Python 环境提取几何与公差：

```powershell
./.venv/Scripts/python.exe ./code/extract_step.py '你的模型.step'
```

默认输出 `work/runs/step-extraction/current/geometry.json`，可用 `--output` 指定位置。包括包围盒、体积、面积、面/边/点数据、圆柱直径与轴线、轴向跨度和邻接关系。几何尺寸统一为 mm。依赖版本见 `code/requirements.txt`，当前工作区已有安装，无须新建环境。

PMI 使用 XDE 读取文件中的语义尺寸、公差和基准信息，并通过共享拓扑关联到面。已验证直径尺寸、上下偏差、平面度数值及其面/特征目标关联。没有读到语义 PMI 时明确输出 `not_found_by_xde` 和空值，不从几何推测形位公差。复杂修饰符、图形 PMI 和外部图纸解读尚未完成；模型内核容差与加工公差分别记录。跨特征的多目标尺寸保留原始角色与关联，不推断为单个孔的尺寸公差。

运行验证测试：

```powershell
./.venv/Scripts/python.exe -m unittest discover -s code -p test_extract_step.py -v
```

Analysis Situs 候选面识别：

```powershell
./code/analysis_situs_probe.ps1 -InputPath '你的模型.step'
```

默认使用 `F:\Program Files\ASitus\asiExe.exe`，其他安装位置可传入 `-Executable`。输出集中在 `work/runs/analysis-situs/current/`，重复运行覆盖 `result.json` 和 `probe.log`。JSON 中的面数不是独立加工特征数量。

将候选面、尺寸和公差合并：

```powershell
./code/analysis_situs_probe.ps1 -InputPath '你的模型.step' -OutputDirectory work/runs/feature-association/current -ExportGeometry
./.venv/Scripts/python.exe ./code/extract_step.py '你的模型.step' --analysis-situs-result work/runs/feature-association/current/result.json --output work/runs/feature-association/current/features.json
```

`-ExportGeometry` 额外保留 `model.brep` 和 `aag.json`，用于检查实际模型及候选面编号。程序核对源文件和导出文件哈希、AAG 邻接关系，再以几何特征签名双向唯一匹配面；重合、歧义或暂不支持的曲面不自动配对。

`features.json` 的 `manufacturing.features` 包含特征类型、组成面、尺寸、位置/轴线、验证状态和 PMI 引用。支持简单圆通孔、平底盲孔、圆柱轴段、长圆通槽及平底长圆型腔；一般型腔、复杂相交特征和无法验证的圆角保留 `needs_review`。深度只在完整边界和端部检查通过后填写。`pmi` 保留源标注及目标关联；未分组和未映射候选另行列出，不能把部分覆盖当作全零件识别完成。

上述命令无界面运行，重复运行更新当前结果。批量遍历目录、断点续跑尚未实现；为不同零件指定不同输出目录可避免结果互相覆盖。

人工确认独立保存在 `data/reviews/<STEP文件名>.review.json`，提取时自动加载，也可用 `--review` 指定文件。目前支持单面内圆角确认：记录源 STEP 的 SHA-256、Analysis Situs 面编号、几何指纹、半径和用户确认依据。文件、几何、候选对应关系或半径不一致时拒绝套用。已确认特征标记 `human_confirmed`，与自动验证分开统计，不补造设计公差。记录属于本地生产数据，按现有 `.gitignore` 不上传；请随原始资料保留。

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
