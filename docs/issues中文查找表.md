# issues 中文查找表

统计来源：当前批次 53 个处理成功的模型。次数按待核对特征记录统计，同一条记录可能有多个 issue。

**这些 issue 表示自动验证未通过或规则覆盖不足，不等于模型一定损坏。** 公差缺失不属于这些几何 issue。

| issue 原文 | 中文含义 | 核对要点 | 特征记录次数 | 涉及模型数 |
| --- | --- | --- | ---: | ---: |
| `connected_candidates_do_not_define_a_verified_machining_feature` | 候选面已连通，但加工特征尚未确认 | 确定是圆角、槽、型腔还是其他结构，并核对组成面；这主要反映规则覆盖不足。 | 551 | 41 |
| `end_condition_unresolved` | 端部开口或底部状态未确定 | 查看两端是否贯通、有平底、锥底、台阶或与其他结构相交。 | 202 | 34 |
| `not_a_simple_open_or_flat_bottom_hole` | 尚不能确定为简单通孔或平底盲孔 | 确认实际孔型，例如锥底孔、台阶孔、复杂孔，或候选本身不是孔。 | 194 | 31 |
| `incomplete_or_intersected_cylinder_wall` | 圆柱壁不完整或可能存在相交结构 | 核对是否为相交孔、半孔、被切开的圆柱面，或候选面分组不完整。 | 39 | 13 |
| `non_circular_wall_boundary` | 圆柱壁存在非圆形边界 | 核对是否有相交孔、槽、平切面等；不一定是坏模型。 | 39 | 13 |
| `end_ring_not_complete` | 端部圆周边界未通过完整性检查 | 检查孔口是否被切开、相交、带缺口，或圆周由多个面/边组成。 | 34 | 12 |
| `wall_boundary_not_at_axial_end` | 圆柱壁边界未与推定轴向端部对应 | 检查中间开口、分段、相交结构，或面/边界对应是否需要调整。 | 6 | 6 |
| `candidate_normal_disagrees_with_hole_or_shaft` | 面的内外朝向与孔/轴候选不符 | 区分内孔壁与外圆柱面；必要时检查实体朝向和模型有效性。 | 0 | 0 |
| `not_a_single_solid` | 模型不是单一实体 | 检查是多实体、装配还是开放曲面；当前简单特征规则要求单实体。 | 0 | 0 |

状态对照：`needs_review`＝待核对；`validated_simple_geometry`＝自动几何验证通过；`human_confirmed`＝人工确认。

数量对照：候选面数不是特征数。多个面可能组成一个孔/槽，同一个面也可能被多个候选组重复使用。

其他核对字段：`unmapped_candidate_face_count`＝候选面尚未与几何对应；`ungrouped_candidate_face_count`＝候选面尚未组成特征；`unlinked_pmi_count`＝源标注尚未关联到特征。
