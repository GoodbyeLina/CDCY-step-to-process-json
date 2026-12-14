# CDCY-step-to-process-json

读取 STEP 文件，提取几何与加工特征，输出供 AI 推导加工工艺的结构化 JSON。项目范围为数据提取与输出；工艺推导和刀路生成由下游系统负责。

生产提取链路使用 OCCT / Analysis Situs 和确定性几何算法；AAGNet 神经网络识别在独立试验中运行。下游 AI 工艺推导尚未接入本仓库。

## 当前进度与入口（2026-12-11）

| 工作 | 当前状态 | 本地结果 |
|---|---|---|
| 几何、语义 PMI 与批量提取 | 已生成53件生产结果；当前还有40件存在待核对项 | `data/output/batch/` |
| 首轮10件人工校核 | 独立确认记录与生产JSON已关联；缺失公差为空 | `data/reviews/`、`data/output/batch/models/` |
| 原始AAGNet与几何约束比较 | 原始预测、孔约束、复合孔、圆角倒角四阶段分别保留 | `work/runs/aagnet-*/current/` |
| 最新圆角倒角试验 | 119组通过规则；41组普通复核+2组外圆用途待确认，总复核109→43 | `work/runs/aagnet-edge-finishing/current/report.html` |
| 槽腔、台阶与复杂孔规则 | 新增直壁单层/多层型腔、完整阶梯/沉头/钻尖组合孔及贯通交叉孔；十件复核仍43项，尚未减少 | `work/runs/prismatic-complex-holes/current/report.html` |
| 本次进度与整理日志 | 路线记录随代码上传，具体清理/验证/上传记录保留本地 | `docs/技术路线记录.md`、`work/runs/workspace-maintenance/current/maintenance.log` |

上轮圆角倒角十件结果的原始代码快照为 `dc3a81f`；随后进行公共函数归并与目录整理，保留原结果及其实现哈希，通过内存重算检查相同特征和尺寸。已有人工参考中的5个圆角、2个圆锥倒角均一致；另64个新通过结构缺少完整独立人工标注，尚需抽检和新样本验收。新增槽腔/复杂孔规则本轮没有解消这十件的剩余候选。试验规则尚未成为生产批处理默认行为，也不代表整件全部特征已识别。

## 可复用代码索引

| 模块 | 用途 | 使用范围 |
|---|---|---|
| `code/extract_step.py` | 几何尺寸、单位、拓扑、语义PMI提取 | 生产基础 |
| `code/step_features.py` | 孔槽分组、几何校验、人工确认重放与PMI关联 | 生产基础，部分纯几何校验被试验复用 |
| `code/analysis_situs_probe.ps1` | 无界面调用Situs，导出候选、AAG与BREP | 生产基础 |
| `code/batch_step.py` | 批量、缓存、单件隔离、超时、失败重试 | 生产入口 |
| `code/production_features.py` | 重放人工确认后组合孔结构，再检查平面和圆锥倒角 | 批处理默认启用 |
| `code/rebuild_step.py` | 仅依JSON（完整B-Rep或等厚支架特征）反向重建STEP并回读自检 | 回环验证工具 |
| `code/aagnet/batch_review.py` | 由正式 JSON 和原始 STEP 生成离线双视图 | 支持同批 AAGNet 样本对照 |
| `code/review_lookup.py` | issue中文索引、模型筛选与核对表 | 人工校核入口 |
| `code/aagnet/common.py` | 标准库JSON读写、SHA-256、双向唯一面映射 | 推理、几何规则、评估共用，不依赖报告或神经网络环境 |
| `code/aagnet/infer.py` | 官方MFInstSeg权重的隔离推理 | 神经网络试验 |
| `code/aagnet/refine.py` | 内外朝向、同轴连通分组与规则调度 | 几何试验入口 `constrain(...)` |
| `code/aagnet/compound.py` | 沉孔、开口沉孔、钻尖盲孔的几何组合 | 试验规则，人工答案不参与搜索 |
| `code/aagnet/edge_finishing.py` | 圆角、平面/圆锥倒角识别与面片组合 | 试验规则，人工答案不参与搜索 |
| `code/aagnet/prismatic.py` | 矩形通槽、口袋、开口台阶、多边形及多层直壁型腔 | 仅精确平面直壁挤出单元；曲面/圆角/倒角交互边界保留复核 |
| `code/aagnet/bores.py` | 多级阶梯孔、阶梯孔加钻尖、完整沉头孔、交叉通孔组合 | 完整端部与名义空腔校验；盲支交叉孔和复杂裁剪保留复核 |
| `code/aagnet/evaluate.py` | 原始预测评估、三维HTML比较报告 | 试验评估 |
| `code/aagnet/constrained_evaluate.py` | 冻结输入上的十件规则比较及完整性检查 | 最新试验运行入口 |

测试保留在 `code/test_*.py`，依赖分别维护于 `code/requirements.txt` 与 `code/aagnet/requirements.txt`。公共函数集中维护，不复制实验目录备份代码。GitHub保存代码、配置、进度及路线记录；原始STEP、生产JSON、人工确认、试验结果、交付包和本机环境按现有忽略规则保留本地，不能仅靠克隆仓库恢复这些数据。

最新槽腔/复杂孔试验使用现有环境运行 `./.venv/Scripts/python.exe ./code/aagnet/constrained_evaluate.py --extended-features`，默认写入 `work/runs/prismatic-complex-holes/current/`，不覆盖生产或前四轮结果。也可通过 `constrain(..., extended_features=True)` 对已有几何与面映射后的预测调用，不读取人工答案；无网络候选的几何也会搜索。单侧L形台阶、两端开口槽可能有多个有效进入方向，保留方向和尺寸的备选解释，不强行指定加工深度。完整圆锥孔口只证明几何沉头形状，不证明紧固件用途。网页仍为只读检查入口。

## 运行说明

使用现有 Python 环境提取几何与公差：

```powershell
./.venv/Scripts/python.exe ./code/extract_step.py '你的模型.step'
```

默认输出 `work/runs/step-extraction/current/geometry.json`，可用 `--output` 指定位置。包括包围盒、体积、面积、面/边/点数据、圆柱直径与轴线、轴向跨度和邻接关系。几何尺寸统一为 mm。依赖版本见 `code/requirements.txt`，当前工作区已有安装，无须新建环境。

PMI 使用 XDE 读取文件中的语义尺寸、公差和基准信息，并通过共享拓扑关联到面。已验证直径尺寸、上下偏差、平面度数值及其面/特征目标关联。没有读到语义 PMI 时明确输出 `not_found_by_xde` 和空值，不从几何推测形位公差。复杂修饰符、图形 PMI 和外部图纸解读尚未完成；模型内核容差与加工公差分别记录。跨特征的多目标尺寸保留原始角色与关联，不推断为单个孔的尺寸公差。

运行验证测试：

```powershell
./.venv/Scripts/python.exe -m unittest discover -s code -p 'test_*.py' -v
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

上述命令无界面运行，重复运行更新当前结果。

独立 AAGNet / MFInstSeg 预训练试验（分支 `experiment/aagnet-mfinstseg`）：

```powershell
./.venv/Scripts/python.exe ./code/aagnet/evaluate.py
```

按首轮核对清单运行十件，工作进程默认使用 `work/aagnet-env/envs/mfinstseg/Scripts/python.exe`，源码和官方权重在 `tools/aagnet/`。CPU 推理依赖固定在 `code/aagnet/requirements.txt`，有效 PythonOCC/OCCT 7.5.1 缓存与 occwl 源码由独立适配器复用，和现有 OCP 提取器在不同进程运行。此命令依赖本机已部署环境，不自动安装或修改依赖。

结果只写入 `work/runs/aagnet-mfinstseg/current/`：逐件 `models/*.aagnet.json`、`summary.json` 和可旋转着色模型的 `report.html`。`--reuse-predictions` 可复用检查点、属性定义、归一化参数及输入哈希匹配的预测，重新生成对照；不重跑网络。面编号通过双向唯一几何签名和邻接检查对应，不能直接照搬面序号。保留官方特征级基准贪心分组，未采用 GUI 中按质心拆分通孔的额外处理。

报告将人工确认与程序验证参考分别统计，只比较有明确大类映射的已知结构。MFInstSeg 的 circular_through_slot 是开口半圆轮廓，不等同于本项目的封闭长圆通槽，不能按英文名称直接映射。复合沉孔、开口沉孔、凸缘等没有直接类别时仅展示预测，不计入该项分数；没有完整真值，不计算全零件准确率或预测精确率。该试验不预测尺寸和公差，不自动采纳网络结果；运行前后核对原模型、人工确认和生产 JSON 哈希。

在冻结的 AAGNet 结果上运行几何约束对比：

```powershell
./.venv/Scripts/python.exe ./code/aagnet/constrained_evaluate.py
```

结果独立写入 `work/runs/aagnet-geometry-constraints/current/`，不会改动原 AAGNet 预测和生产 JSON。无需重训或重新推理：同一份预测输入新几何后处理，便于单独评价约束的作用。程序重新提取几何，不读取人工特征答案进行分组；按同轴、同半径、直接邻接区分孔壁，并用裁剪面上的双侧材料采样核对内外朝向。外圆只输出外圆柱面，凸缘/轴段用途仍待确认。简单孔还需通过面积、圆周和端部检查；同轴变径台阶、不完整边界和复杂底部保持复核状态。平底盲孔仅在底面为该孔独占的完整圆盘时包含底面并通过检查。

新报告提供原始/当前着色切换、参考组和预测组高亮、全部候选的中文复核原因及一键定位。`geometry_checks_passed` 仅表示本轮简单孔几何检查通过；`needs_review` 仍需人工确认；`hole_label_rejected` 表示孔判断被几何否决，外圆的加工语义未确认。分组及类别匹配不等于已通过几何检查，更不等于人工确认；开发用十件的结果不能当作独立新模型准确率。

在同一批十件上启用沉孔、开口沉孔与钻尖盲孔自动组合：

```powershell
./.venv/Scripts/python.exe ./code/aagnet/constrained_evaluate.py --compound-holes
```

独立输出 `work/runs/aagnet-compound-holes/current/`，每件一份 `models/*.compound.json`，另有 `summary.json` 和 `report.html`。原生产 JSON、原始 AAGNet 预测及上一轮几何约束结果均不覆盖，并核对前后哈希。报告可切换三个阶段的着色、高亮候选面组、查看复合孔尺寸和面角色。新规则作为可选试验后处理，尚未接入生产批处理默认流程。

组合算法不读取人工确认答案：从内圆柱面分组寻找共轴、不同直径、共享垂直台阶的孔段；验证完整环形台阶或开口圆弧壁，组成沉孔。开口沉孔的共享底面仅为上下文，不归属于单个孔。盲孔要求完整圆柱壁与同轴完整锥底连接，检查锥尖外侧为实体，分别计算圆柱段深、钻尖全角、高度和到尖总深。名义圆柱/圆锥体积须无材料阻挡；重叠多解、多级变径、沉孔叠加钻尖等不支持情形继续复核。尺寸来源为几何，公差保留空值，没有推断实际加工历史。

首轮十件中的 5 个完整沉孔、4 个开口沉孔、1 个钻尖盲孔均与已有人工确认的组成面、结构类型及已有计算尺寸一致。它们作为新增结构指标单独统计，不混入没有对应类别的 MFInstSeg 旧大类指标；这是开发样本上的局部参考一致性，不代表整件准确率。旧大类人工参考的分组/类别一致为 9/10，程序通孔参考仍为 38/38；尚未验证的圆角、倒角及槽腔仍需人工复核。

特征编号 `F0001` 是原提取结果中的特征（报告参考），`P0001` 是原始 AAGNet 预测，`C0001` 是几何约束后面组。字母表示来源，数字是该零件该次结果内的序号，不是 Situs 面号、特征类型或确认等级；不同前缀的相同数字不保证对应，重跑可能变号。定位实体使用模型名和 Situs 面号，确认与验证状态读取 `status`。

继续启用圆角与倒角的自动识别和面片组合（同时保留复合孔规则）：

```powershell
./.venv/Scripts/python.exe ./code/aagnet/constrained_evaluate.py --edge-finishing
```

独立输出 `work/runs/aagnet-edge-finishing/current/`：逐件 `models/*.finishing.json`、`summary.json` 和 `report.html`。保护生产结果以及前三轮试验目录，禁止输出目录与冻结输入目录重叠。没有重新推理、重训或改动依赖；新规则直接读取几何，识别后才读取人工参考作比较，默认批处理未启用该试验。

圆角仅自动通过具有两个不同轴向支撑、G1相切、有效圆弧区域及一致材料朝向的解析圆柱过渡；相邻同轴同半径面片才组合。平面倒角验证两条边界及两侧平面支撑，反算虚拟尖角的两侧退让；还要求退让量严格小于各支撑面的保留宽度，防止大主体面被两个小倒角反认成倒角。非等距倒角分别输出两侧尺寸，C值为空。圆锥倒角要求匹配圆柱与垂直平面边界，按同一圆锥及尺寸范围组合分片。变半径、环面/球面过渡、复杂裁剪、支撑过窄或有歧义的情形继续复核；这些保守规则可能漏掉真实特征，不推断设计意图。公差仍为空。

十件本轮通过5个圆角、61个平面倒角、5个圆锥倒角。已有人工参考中的5个圆角和2个圆锥倒角，其面组、结构及尺寸均匹配；其余64个没有完整独立人工标注，应先抽检。既有48个已验证孔特征的组成面、类型和计算尺寸不变。`needs_review` 从107组降至41组，另有2组外圆用途待确认；按 `review_required` 总计109→43组，减少66组，约60.6%。原常规待核对唯一面数137→66，没有丢弃未验证面以减少计数。报告提供逐件比较、剩余项定位、圆角倒角尺寸表和验证状态着色：绿为规则通过、橙为待复核、紫为孔标签拒绝但外圆用途未确认、灰为未分组。队列减少不等于人工工时实测，也不表示整件全部特征已覆盖。

批量识别整个文件夹（默认递归识别 `.step/.stp`，忽略大小写）。生产入口自动使用已验证的几何规则处理平底和钻尖盲孔、台阶孔、锥形孔口、交叉通孔以及平面和圆锥倒角，无需网络推理。人工确认优先，组合孔覆盖的孔段和倒角不另计，候选组剩余面按连通性重新分组。

```powershell
./.venv/Scripts/python.exe ./code/batch_step.py 'data/raw/2026/7-8' --output 'data/output/batch-7-8'
./.venv/Scripts/python.exe ./code/aagnet/batch_review.py 'data/output/batch-7-8' 'deliverables/第二批7-8-三维特征复核.html' --title '第二批 7–8 · 三维特征复核'
```

默认输出到 `data/output/batch/`：`models/` 下按输入的相对目录保存每个零件的一份 JSON，例如 `models/子目录/零件.STEP.json`；扩展名和相对目录保留，同名文件不相互覆盖。`batch-summary.json` 汇总处理状态、错误、待核对项和 PMI 缺失情况，并在每件处理后更新。另保留一个固定的 `.batch.lock` 防止同时写入同一批次。

- 同一文件夹再次运行：跳过输入、人工确认、程序及运行库未变化且输出完整的成功项，自动重试失败或中断项。
- 修复模型后只重试失败项：追加 `--retry-failed`。若需全部重跑，追加 `--force`。
- 自定义输出：`--output 'data/output/另一批次'`。同一输出目录绑定同一输入根目录；更换输入根目录请使用另一输出目录。
- 只更新正在核对的零件：追加 `--only 'YG260606-90-12A.step'`；可以重复 `--only` 指定多件。其他模型保留原结果，汇总标记 `not_selected`，后续普通批处理仍会按各自版本指纹判断是否更新。
- `manufacturing.features` 保存当前有效的 F 组。`geometry_checks_passed` 表示组合规则通过，`validated_simple_geometry` 表示基础几何通过，汇总中的 `geometry_checks_passed` 是两者之和。网页中的孔结构和倒角是通过组的子集。被替换的旧组号仅用于追溯，跨批次应以源文件哈希和面号核对。
- `candidate_face_ids` 保留映射后的 Analysis Situs 候选面。网页左图使用这些原始候选，右图直接读取本次 JSON。尺寸按字段后缀读取，`_mm` 为毫米，`_deg` 为度。
- 每个识别/提取阶段默认超时 180 秒，可用 `--timeout 300` 调整；单件超时、程序崩溃或坏文件不阻断其他模型。
- `--no-recursive` 只处理当前目录。`--reviews-dir 'data/reviews'` 指定人工确认目录。先查相对目录下的同名确认，再查根目录同名确认。共享目录中的同名记录若未曾用于本件，且哈希能匹配其他批次的同名 STEP，则仅在批次清单标记 `review_not_applied`，本件继续自动识别。其他不匹配的记录仍报错。
- 中间 BREP、AAG 和详细日志默认在临时目录处理后清理；只有显式 `--keep-debug` 才保存到输出目录 `.debug/`。源 STEP 不修改。
- 处理失败会移除本程序此前生成的该件旧结果，避免把旧数据当作本次成功；不覆盖不属于本批次的已有文件。输入中移除的模型不再列入本次汇总，其历史输出不自动清理，消费结果应以本次汇总中的成功项为准。
- 批处理结束：有失败项时返回码为 1，启动配置错误为 2；成功处理不等于所有特征均已识别，仍须检查 `needs_review` 和 `partial_feature_coverage`。

支持 Windows PowerShell 5.1 与 PowerShell 7。临时 Tcl 脚本明确采用 UTF-8 无 BOM，避免旧版 PowerShell 默认 BOM 导致 `invalid command name "ï»¿set"`。可在安装了 Analysis Situs 的本机设置 `$env:CDCY_TEST_ASITUS='1'` 后运行上述测试，额外验证两个 PowerShell 宿主的真实整流程。

核对批次问题时，查看 [issues 中文查找表](docs/issues中文查找表.md)。重新生成中文查找表与 10 个少量候选面模型的核对清单：

```powershell
./.venv/Scripts/python.exe ./code/review_lookup.py
```

清单写入 `data/output/batch/人工核对清单.md`，包含原始 STEP/JSON 链接、Analysis Situs 面编号、当前全部特征和尺寸，以及待填写结论。按候选面去重后 1～9 个筛选，优先少面数并减少镜像重复；会核对源文件和输出哈希，避免核对过期结果。它是反馈工作表，修改 Markdown 不会自动确认特征。

人工确认独立保存在 `data/reviews/<STEP文件名>.review.json`，提取时自动加载，也可用 `--review` 指定文件。支持内/外圆角、圆锥倒角、完整平底沉孔、钻尖锥底盲孔确认：记录源 STEP 的 SHA-256、全部组成面的 Analysis Situs 编号与几何指纹，以及用户判断依据。文件、几何或候选对应关系不一致时拒绝套用。已确认特征标记 `human_confirmed`，与自动验证分开统计，不补造设计公差。记录属于本地生产数据，按现有 `.gitignore` 不上传；请随原始资料保留。

圆角与圆锥倒角混在同一候选组时，按已确认的面拆成独立特征；未确认的剩余面保留待核对，不丢失。外圆角与内圆角分别检查面的朝向。圆锥倒角保存轴向/径向退让、倒角半角和圆锥顶角；例如90°圆锥顶角对应45°半角，不能写成90°倒角。C尺寸仅在等距45°时给出，并注明尺寸由几何计算。拆分后按源 PMI 目标重新关联，不把整组公差复制到所有子特征。这是人工结构确认后的几何提取，不是通用自动倒角识别。

局部孔壁被铣削台阶截断的通孔可通过 `interrupted_through_hole` 确认，绑定孔壁面及相交台阶面的指纹。程序检查孔壁共轴等半径、相交平面位于轴向范围内部、两端孔轴离开实体，并通过布尔相交检查轴线未被材料阻挡。结果仍为 `through_hole`，附局部孔壁截断标记。轴向包络单列，`depth_mm` 保留空值，避免误当作均匀完整孔壁深度或钻削行程。铣削原因来自用户说明，几何只验证相交关系，不推断历史加工顺序。

沉孔确认会合并大小孔壁和环形台阶，不再重复计为两个通孔与一个型腔；锥底盲孔确认会合并圆柱壁和钻尖锥底，分别保存圆柱段深、钻尖高度、钻尖角和到锥尖总深。完整面组仍必须通过共轴、完整面积、端部开口/闭合及共享拓扑等几何验证。用户确认结构类型不代表人工标注了尺寸或公差，这些来源分别记录。

侧向开口沉孔使用 `open_counterbore` 确认，将完整小孔壁与不完整的大孔圆弧壁合并。共享台阶面作为上下文绑定指纹，验证共轴、台阶位置、小孔完整性、两端圆弧及名义大孔空间无材料阻挡；输出大小孔尺寸、轴向深度及 `wall_condition=side_open`。共享台阶不作为整面归属于单个沉孔，不据此将共享面的 PMI 自动附加到每个孔。

凸缘外圆柱面使用 `external_cylindrical_flange` 确认，完整覆盖一个待核对轴候选组，检查外圆朝向、同轴等半径、连通关系和报告外径。支持被槽切开的外圆壁；上/下端及带槽说明来自用户，尺寸由几何计算。`axial_span_mm` 仅为圆柱面轴向范围，`flange_total_thickness_mm`、`depth_mm` 保留空值，不将其解释为包含槽、倒角的凸缘总厚度或钻孔深度。

已在首轮 10 个模型清单中开始核对后，可用 `./.venv/Scripts/python.exe ./code/review_lookup.py --preserve-selection` 更新原名单的确认进度，避免把已完成的模型替换成新模型。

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
