"""中文 issue 查找表与源文件绑定的人工复核清单生成器。

职责：
    汇总批处理中所有成功模型的待核对几何 issue 频次，并筛选少量待核对候选面的代表性模型，
    将 OCP 几何面号反查为 Analysis Situs 面编号，生成便于人工对照原始 STEP 复核的 Markdown 清单。

输入：
    - batch_dir：批处理输出目录（包含 `batch-summary.json` 及各单模型 JSON）。
    - count：人工核对清单默认挑选的模型数量（默认 10）。
    - preserve_selection：是否沿用已有清单中的首轮模型名单，仅刷新其确认进度。

输出：
    - `docs/issues中文查找表.md`（或指定 issue_output）：英文 issue 编码的中文解释与批次统计表。
    - `<batch_dir>/人工核对清单.md`（或指定 selection_output）：带原始 STEP/JSON 链接与
      Analysis Situs 面号的人工复核工作表。
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
# 几何自动校验 issue 英文编码 -> (中文简述, 人工核对要点)
ISSUES = {
    'end_condition_unresolved': ('端部开口或底部状态未确定', '查看两端是否贯通、有平底、锥底、台阶或与其他结构相交。'),
    'end_ring_not_complete': ('端部圆周边界未通过完整性检查', '检查孔口是否被切开、相交、带缺口，或圆周由多个面/边组成。'),
    'incomplete_or_intersected_cylinder_wall': ('圆柱壁不完整或可能存在相交结构', '核对是否为相交孔、半孔、被切开的圆柱面，或候选面分组不完整。'),
    'non_circular_wall_boundary': ('圆柱壁存在非圆形边界', '核对是否有相交孔、槽、平切面等；不一定是坏模型。'),
    'not_a_simple_open_or_flat_bottom_hole': ('尚不能确定为简单通孔或平底盲孔', '确认实际孔型，例如锥底孔、台阶孔、复杂孔，或候选本身不是孔。'),
    'connected_candidates_do_not_define_a_verified_machining_feature': ('候选面已连通，但加工特征尚未确认', '确定是圆角、槽、型腔还是其他结构，并核对组成面；这主要反映规则覆盖不足。'),
    'wall_boundary_not_at_axial_end': ('圆柱壁边界未与推定轴向端部对应', '检查中间开口、分段、相交结构，或面/边界对应是否需要调整。'),
    'candidate_normal_disagrees_with_hole_or_shaft': ('面的内外朝向与孔/轴候选不符', '区分内孔壁与外圆柱面；必要时检查实体朝向和模型有效性。'),
    'not_a_single_solid': ('模型不是单一实体', '检查是多实体、装配还是开放曲面；当前简单特征规则要求单实体。'),
}
# 特征类型英文编码 -> 中文工艺名称
TYPES = {
    'through_hole': '圆通孔', 'flat_bottom_blind_hole': '平底盲孔',
    'cylindrical_hole_candidate': '圆柱孔候选', 'cylindrical_shaft_segment': '圆柱轴段',
    'shaft_candidate': '轴候选', 'through_obround_slot': '长圆通槽',
    'flat_bottom_obround_pocket': '平底长圆型腔', 'cavity_candidate_group': '槽腔候选面组',
    'blend_candidate_group': '圆角候选面组', 'internal_fillet': '内圆角',
    'counterbore': '平底沉孔', 'open_counterbore': '侧向开口沉孔', 'drill_point_blind_hole': '钻尖锥底盲孔',
    'external_fillet': '外圆角', 'conical_chamfer': '圆弧边圆锥倒角',
    'external_cylindrical_flange': '凸缘外圆柱面',
    'planar_chamfer': '平面倒角', 'multi_step_through_hole': '多级台阶通孔',
    'multi_step_flat_bottom_blind_hole': '多级平底盲孔', 'stepped_drill_point_blind_hole': '台阶钻尖盲孔',
    'countersunk_through_hole': '锥形沉头通孔', 'countersunk_blind_hole': '锥形沉头盲孔',
    'intersecting_hole_network': '交叉通孔组合',
}
# 特征验证状态与基础曲面类型的中文映射
STATES = {'needs_review': '待核对', 'validated_simple_geometry': '基础几何验证通过',
          'geometry_checks_passed': '组合规则验证通过', 'human_confirmed': '已人工确认'}
SURFACES = {'Cylinder': '圆柱面', 'Plane': '平面', 'Cone': '圆锥面', 'Sphere': '球面',
            'Torus': '环面', 'BSplineSurface': 'B样条曲面', 'BezierSurface': '贝塞尔曲面'}


def read(path):
    """以 utf-8-sig 读取 JSON 文件，兼容带 BOM 的文本。"""
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def link(path, label):
    """生成 Markdown 本地文件链接；用尖括号包裹 POSIX 路径以兼容空格和中文字符。"""
    return f'[{label}](<{Path(path).resolve().as_posix()}>)'


def ids_text(ids):
    """将面编号集合升序排列并以中文顿号连接；为空时返回“无”。"""
    return '、'.join(map(str, sorted(ids))) or '无'


def review_faces(data):
    """汇总模型全部待核对的 Analysis Situs 面编号并构建几何面到 AS 面的一一反查表。

    参数：
        data: 单模型完整结果字典。
    返回：
        (pending_asi, missing, reverse)：
        - pending_asi: 去重后的待核对 Analysis Situs 面号集合（含待核对特征、未分组及未映射候选面）。
        - missing: 存在待核对几何面但无法反查到 Analysis Situs 编号的几何面集合。
        - reverse: `{geometry_face_id: analysis_situs_face_id}` 反向映射字典。
    """
    m = data['manufacturing']
    mapping = {int(k): v for k, v in m['face_mapping']['analysis_situs_to_geometry'].items()}
    reverse = {}
    for asi, geo in mapping.items():
        # 严格校验双射：若两个 Analysis Situs 面映射到同一几何面，必须报错避免人工看错面号
        if geo in reverse:
            raise ValueError('Ambiguous reverse face mapping')
        reverse[geo] = asi
    pending_geo = {i for f in m['features'] if f['status'] == 'needs_review' for i in f['face_ids']}
    pending_geo.update(i for values in m.get('candidate_faces_not_grouped', {}).values() for i in values)
    missing = pending_geo - reverse.keys()
    pending_asi = {reverse[i] for i in pending_geo if i in reverse}
    pending_asi.update(i for values in m['face_mapping'].get('unmapped_candidates', {}).values() for i in values)
    return pending_asi, missing, reverse


def select(rows, count):
    """筛选适合首轮人工复核的轻量模型：待核对候选面 1～9 个且无映射缺失。

    在候选数量足够时优先排除文件名包含“镜向/镜像/mirror”的镜像件，减少重复核对工作量，
    并按待核对候选面数升序选取前 count 个。
    """
    eligible = [r for r in rows if 0 < len(r['pending']) < 10 and not r['missing']]
    # Prefer independent shapes over named mirror copies if enough are available.
    non_mirrors = [r for r in eligible if not any(word in r['relative'].casefold() for word in ('镜向', '镜像', 'mirror'))]
    pool = non_mirrors if len(non_mirrors) >= count else eligible
    pool.sort(key=lambda r: (len(r['pending']), r['relative'].casefold()))
    return pool[:count], len(eligible)


def measurements(feature, faces):
    """将特征的几何尺寸字典格式化为易读的中文测量摘要。

    若特征为尚未提取结构化尺寸的候选面组，则回退列举其组成面的曲面类型及半径。
    """
    g = feature['geometry']
    names = {'diameter_mm': '直径', 'radius_mm': '半径', 'width_mm': '宽',
             'overall_length_mm': '总长', 'depth_mm': '深度', 'axial_span_mm': '轴向跨度',
             'pilot_diameter_mm':'小孔直径', 'counterbore_diameter_mm':'沉孔直径',
             'counterbore_depth_mm':'沉孔深', 'total_depth_mm':'总轴向长度',
             'cylindrical_depth_mm':'圆柱段深', 'total_depth_to_tip_mm':'到钻尖总深',
             'axial_setback_mm':'轴向退让', 'radial_setback_mm':'径向退让','c_size_mm':'C尺寸',
             'setback_a_mm':'A侧退让','setback_b_mm':'B侧退让','total_axial_depth_mm':'轴向总深'}
    parts = [f'{label} {g[key]:.3f} mm' for key, label in names.items() if g.get(key) is not None]
    if feature['type']=='external_cylindrical_flange':
        parts.append('圆柱面轴向跨度不等于凸缘总厚度；总厚度未确定')
        if g.get('slot_present') is True:
            parts.append('用户确认该端存在槽')
    if g.get('wall_condition')=='side_open':
        parts.append('大孔侧壁向侧面开口，非完整圆周')
    if g.get('wall_condition')=='locally_interrupted_by_milled_surface':
        parts.append(f'孔壁被铣削台阶局部截断；轴向包络 {g["nominal_axial_extent_mm"]:.3f} mm（不等于完整壁深）')
    if g.get('chamfer_angle_deg') is not None:
        parts.append(f'倒角半角 {g["chamfer_angle_deg"]:.3f}°（圆锥顶角 {g["cone_included_angle_deg"]:.3f}°）')
    if not parts:
        info = []
        for fid in feature['face_ids']:
            face = faces[fid]
            geo = face['geometry']
            text = SURFACES.get(face['surface_type'], face['surface_type'])
            if 'radius_mm' in geo:
                text += f' R{geo["radius_mm"]:.3f}'
            if text not in info:
                info.append(text)
        parts.append('；'.join(info))
    return '；'.join(parts) or '见原 JSON'


def generate(batch_dir, count=10, issue_output=None, selection_output=None, preserve_selection=False):
    """校验批处理结果与源文件一致性，并写出中文 issue 查找表和人工核对清单。

    参数：
        batch_dir: 批处理输出根目录（需包含 `batch-summary.json`）。
        count: 选取的模型数量上限。
        issue_output: 查找表输出路径，默认 `docs/issues中文查找表.md`。
        selection_output: 核对清单输出路径，默认 `<batch_dir>/人工核对清单.md`。
        preserve_selection: 为 True 且目标清单已存在时，按原二级标题保留首轮模型顺序并刷新状态。
    返回：
        (selected, eligible)：最终选中的模型行列表与符合筛选条件的模型总数。
    """
    batch_dir = Path(batch_dir).resolve()
    manifest = read(batch_dir/'batch-summary.json')
    input_root = Path(manifest['input_root'])
    rows, counts, model_counts = [], Counter(), Counter()
    for item in manifest['items']:
        if item.get('state') != 'success':
            continue
        result_path = batch_dir/item['output']
        # 双重哈希防脱节：既验证单模型 JSON 未被手工篡改，也验证原始 STEP 未被替换
        if hashlib.sha256(result_path.read_bytes()).hexdigest() != item['output_sha256']:
            raise ValueError(f'Batch result changed after processing: {result_path}')
        data = read(result_path)
        source = input_root/item['relative_source']
        if hashlib.sha256(source.read_bytes()).hexdigest() != data['source']['sha256']:
            raise ValueError(f'Source STEP changed; rerun processing before review: {source}')
        pending, missing, reverse = review_faces(data)
        seen = set()
        for feature in data['manufacturing']['features']:
            if feature['status'] == 'needs_review':
                counts.update(feature['issues']); seen.update(feature['issues'])
        model_counts.update(seen)
        rows.append({'relative': item['relative_source'], 'data': data, 'json': result_path,
                     'source': source, 'pending': pending,
                     'missing': missing, 'reverse': reverse})
    selected, eligible = select(rows, count)
    selection_output = Path(selection_output or batch_dir/'人工核对清单.md')
    retained = False
    if preserve_selection and selection_output.is_file():
        import re
        names=re.findall(r'^## \d+\. (.+)$',selection_output.read_text(encoding='utf-8'),flags=re.MULTILINE)
        by_name={r['relative']:r for r in rows}
        if not names or any(name not in by_name for name in names):
            raise ValueError('Cannot restore the existing review selection')
        selected=[by_name[name] for name in names]
        retained=True
    lookup = ['# issues 中文查找表', '',
              f'统计来源：当前批次 {len(rows)} 个处理成功的模型。次数按待核对特征记录统计，同一条记录可能有多个 issue。', '',
              '**这些 issue 表示自动验证未通过或规则覆盖不足，不等于模型一定损坏。** 公差缺失不属于这些几何 issue。', '',
              '| issue 原文 | 中文含义 | 核对要点 | 特征记录次数 | 涉及模型数 |',
              '| --- | --- | --- | ---: | ---: |']
    for code in sorted(set(ISSUES) | set(counts), key=lambda x: (-counts[x], x)):
        meaning, action = ISSUES.get(code, ('尚未翻译', '请保留原文反馈，不能自动确认。'))
        lookup.append(f'| `{code}` | {meaning} | {action} | {counts[code]} | {model_counts[code]} |')
    lookup += ['', '状态对照：`needs_review`＝待核对；`validated_simple_geometry`＝基础几何验证通过；`geometry_checks_passed`＝组合规则验证通过；`human_confirmed`＝人工确认。', '',
               '数量对照：候选面数不是特征数。多个面可能组成一个孔/槽，同一个面也可能被多个候选组重复使用。', '',
               '其他核对字段：`unmapped_candidate_face_count`＝候选面尚未与几何对应；`ungrouped_candidate_face_count`＝候选面尚未组成特征；`unlinked_pmi_count`＝源标注尚未关联到特征。', '']
    lines = ['# 十个模型人工核对清单', '',
             (f'保留首轮选定的 {len(selected)} 个模型，更新其确认进度，不替换已确认的模型。目前共 {sum(len(r["pending"]) for r in selected)} 个待核对候选面。' if retained else f'符合“待核对候选面去重后 1～9 个”的模型共 {eligible} 个，本次选出 {len(selected)} 个，合计 {sum(len(r["pending"]) for r in selected)} 个不同候选面（按模型分别计数）。'), '',
             '优先少面数，并在数量足够时排除名称中标明的镜像副本，减少重复核对。', '',
             '**本清单中的面编号均为 Analysis Situs 编号。** 已将几何提取器编号反查为 Analysis Situs 编号；不会直接混用两边的编号。', '',
             '请打开清单链接的原始 STEP 后按面编号核对；若先修复、合并面或编辑模型，编号可能变化，应重新提取后再确认。', '',
             '候选面统计取待核对特征组成面、未分组候选面、未映射候选面的并集；不重复计数，不包括已自动验证或已人工确认的面。辅助底面另列。', '',
             '请逐件检查：候选的实际类型、哪些面应组成同一特征、尺寸是否正确，以及模型中是否有未列出的结构。公差没有依据就留空。', '',
             '| 序号 | 模型 / 原始 STEP | 待核对候选面数 | Analysis Situs 候选面编号 | 当前特征记录数 |',
             '| ---: | --- | ---: | --- | ---: |']
    for index, row in enumerate(selected, 1):
        lines.append(f'| {index} | {link(row["source"], row["relative"])} | {len(row["pending"])} | {ids_text(row["pending"])} | {len(row["data"]["manufacturing"]["features"])} |')
    for index, row in enumerate(selected, 1):
        data, reverse = row['data'], row['reverse']
        faces = {f['id']: f for f in data['faces']}
        lines += ['', f'## {index}. {row["relative"]}', '',
                  f'{link(row["source"], "打开 STEP")} · {link(row["json"], "打开完整 JSON")}', '',
                  f'源文件 SHA-256：`{data["source"]["sha256"]}`', '',
                  f'待核对候选面：**{ids_text(row["pending"])}**。以下列出当前全部特征记录，便于你整体确认。', '',
                  '| 特征编号 | 当前类型 | 状态 | Analysis Situs 组成面 | 辅助底面 | 程序测得尺寸或曲面 | issue | 你的结论 |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- |']
        covered = set()
        for f in data['manufacturing']['features']:
            covered.update(f['face_ids'] + f['support_face_ids'])
            asi = [reverse[i] for i in f['face_ids'] if i in reverse]
            support = [reverse[i] for i in f['support_face_ids'] if i in reverse]
            issues = '；'.join(ISSUES.get(code, (code, ''))[0] for code in f['issues']) or '无'
            conclusion='已保存你的确认' if f['status']=='human_confirmed' else '可继续整体核对'
            lines.append(f'| {f["id"]} | {TYPES.get(f["type"], f["type"])} | {STATES.get(f["status"], f["status"])} | {ids_text(asi)} | {ids_text(support)} | {measurements(f, faces)} | {issues} | {conclusion} |')
        exterior = [reverse[i] for i in faces.keys()-covered if i in reverse]
        lines += ['', f'未纳入上述特征记录的面：{ids_text(exterior)}。其中可能有正常外形/基面，**不能据此直接判定漏识别**；请对照模型补充实际遗漏结构。', '',
                  '反馈可直接发在聊天中，例如：', '',
                  f'> 模型：{row["relative"]}', '>',
                  '> Fxxxx（面……）：确认为……；组成面……；尺寸沿用程序值 / 应为……。', '>',
                  '> 漏识别结构：无 / 面……属于……。', '']
    lines += ['---', '', '这是核对工作表，不是程序可自动执行的人工确认 JSON。直接修改本表不会改变识别结果；你反馈结论后再写入有源文件绑定和几何校验的确认记录。目前已支持内/外圆角、圆锥倒角、完整平底沉孔和钻尖锥底盲孔的确认导入；其他类型仍需对应验证，不能只改类型字段冒充已确认。', '']
    issue_output = Path(issue_output or ROOT/'docs/issues中文查找表.md')
    selection_output = Path(selection_output or batch_dir/'人工核对清单.md')
    for path, content in ((issue_output, lookup), (selection_output, lines)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('\n'.join(content), encoding='utf-8')
    return selected, eligible


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-dir', type=Path, default=ROOT/'data/output/batch')
    parser.add_argument('--count', type=int, default=10)
    parser.add_argument('--preserve-selection', action='store_true', help='Update progress for the models already listed instead of selecting replacements')
    args = parser.parse_args()
    if args.count <= 0:
        parser.error('--count must be positive')
    selected, eligible = generate(args.batch_dir, args.count,preserve_selection=args.preserve_selection)
    print(f'Eligible: {eligible}; selected: {len(selected)}')
    for index, row in enumerate(selected, 1):
        print(f'{index}. {row["relative"]}: {ids_text(row["pending"])}')
