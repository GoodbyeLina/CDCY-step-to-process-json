"""从已完成的 STEP 批次目录构建可离线打开的只读三维特征复核单页。

模块职责：
    1. 校验批次清单（`batch-summary.json`）、原始 STEP 与生产 JSON 的 SHA-256 一致性；
    2. 按需为每件模型生成并缓存轻量化三维预览网格，验证网格面集与 JSON 面集完全对应；
    3. 组装正式几何判定结果（Analysis Situs 候选 vs 正式 F 组）及可选的 AAGNet 试验对照结果
       （原始 P 组 vs 几何约束修正 C 组）；
    4. 内嵌 `feature_review.css`、`feature_review.js`、`batch_review.js` 与逐件 JSON 数据，
       输出单文件离线交互式复核网页。

输入：
    - `batch`：已完成批次的输出目录（含 `batch-summary.json` 及逐件提取 JSON）。
    - `--cache`：可选的三维显示网格缓存目录（未指定时使用临时目录）。
    - `--title`：网页标题。

输出：
    - `output`：单文件只读离线 HTML 复核网页（可直接用浏览器打开，无外链依赖）。
"""
import argparse
from collections import Counter
import html
import json
from pathlib import Path
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from OCP.TopAbs import TopAbs_FACE
from aagnet.common import read, sha, write
from aagnet import bores
from aagnet.evaluate import preview_mesh, review_panel, TYPE_ZH, REASON_ZH
from extract_step import mapped, read_pmi


def prepare(batch, cache):
    """校验批次完整性，读取每件零件的正式 JSON，并生成或复用对应的三维预览网格缓存。

    参数：
        batch (Path): 批次输出目录（需包含 `batch-summary.json`）。
        cache (Path): 预览网格缓存根目录，按 `output_sha256` 自动判断缓存是否失效。

    返回：
        list[tuple[dict, Path]]: 每件零件的 `(正式JSON数据, 网格缓存文件路径)` 列表。
    """
    manifest = read(batch / 'batch-summary.json')
    if manifest['status'] != 'completed':
        raise ValueError('Batch is not complete')
    results = []
    for i, item in enumerate(manifest['items'], 1):
        if item['state'] != 'success':
            raise ValueError(item['relative_source'])
        path = batch / item['output']
        src = Path(manifest['input_root']) / item['relative_source']
        data = read(path)
        # 严格校验原始 STEP、批次清单与正式 JSON 的哈希一致性，防止旧网格或错配数据进入复核页
        if not (sha(path) == item['output_sha256'] and sha(src) == item['source_sha256']
                == data['source']['sha256'] and data['batch']['relative_source'] == item['relative_source']):
            raise ValueError(f'Changed input or JSON: {src}')
        dest = cache / (item['relative_source'] + '.json')
        if 'candidate_face_ids' not in data['manufacturing']:
            raise ValueError(f'Rerun batch_step.py with production rules before review: {src}')
        if not dest.exists() or read(dest)['digest'] != item['output_sha256']:
            print(i, src.name, flush=True)
            # 复制至临时纯 ASCII 路径后交由 OCCT 离散化，避免中文路径兼容问题
            with tempfile.TemporaryDirectory(prefix='cdcy-view-') as tmp:
                local = Path(tmp) / 'input.step'
                shutil.copyfile(src, local)
                _, shape = read_pmi(local, with_shape=True)
                mesh = preview_mesh(shape, mapped(shape, TopAbs_FACE))
                # 确认每张几何面均生成了有效三角片，避免三维视窗出现缺面或无法点选
                if {f['geometry_face_id'] for f in mesh if f['triangles']} != {f['id'] for f in data['faces']}:
                    raise ValueError(f'Incomplete mesh: {src}')
                write(dest, dict(digest=item['output_sha256'], mesh=mesh))
        results.append((data, dest))
    return results


# 批量复核页特征类型中文映射（在 evaluate.TYPE_ZH 基础上补充候选组与细分台阶孔文案）
TYPES = dict(TYPE_ZH, cylindrical_hole_candidate='圆柱孔候选', cavity_candidate_group='型腔候选',
             blend_candidate_group='过渡面候选', shaft_candidate='轴段候选',
             counterbore='台阶孔（完整沉孔）', open_counterbore='开口台阶孔',
             multi_step_through_hole='多级台阶孔（通孔）',multi_step_flat_bottom_blind_hole='多级台阶孔（平底盲孔）',
             stepped_drill_point_blind_hole='台阶孔（钻尖盲孔）',
             flat_bottom_blind_hole='平底盲孔', circular_end_pocket='圆端型腔',
             rectangular_through_step='矩形贯通台阶', triangular_blind_step='三角盲台阶',
             rectangular_blind_step='矩形盲台阶', Oring='O 形圈槽',
             v_circular_end_blind_slot='竖向圆端盲槽')
# 复核原因中文映射
REASONS = dict(REASON_ZH, connected_candidates_do_not_define_a_verified_machining_feature=
               '相邻候选面已归为一组，仍需人工确认特征类型及其边界。')
# Analysis Situs 候选识别命令名 -> 中文特征大类
COMMANDS = {'recognize-shafts':'轴段', 'recognize-holes':'孔', 'recognize-cavities':'型腔',
            'recognize-blends':'过渡面'}
PASS = 'geometry_checks_passed'
RAW = 'raw_neural_prediction'


def size(values):
    """将毫米尺寸序列格式化为去尾零的 `a × b mm` 展示字符串。"""
    return ' × '.join(f'{v:.3f}'.rstrip('0').rstrip('.') for v in values) + ' mm'


def feature(f, faces, source, status):
    """将单条特征记录（正式 F 组、AAGNet P 组或约束 C 组）整理为前端视窗消费的特征组对象。

    参数：
        f (dict): 原始特征记录字典。
        faces (list[int]): 该特征包含的 1-based 几何面号列表。
        source (str): 特征来源说明文案（如“孔结构几何校验”、“AAGNet 原始预测”）。
        status (str): 标准化后的复核状态码。

    返回：
        dict: 包含 `stage`、`id`、`status`、`name`、`faces`、`detail`、`issues` 的特征组字典。
    """
    kind = f.get('type') or f['class']
    lines = [source]
    geo = f.get('geometry') or {}
    if kind in ('planar_chamfer', 'conical_chamfer'):
        if geo.get('c_size_mm') is not None:
            lines.append(f"等距倒角 C{geo['c_size_mm']:.6g}（mm）")
        if kind=='planar_chamfer':
            lines.append(f"两侧退让 {geo['setback_a_mm']:.6g} / {geo['setback_b_mm']:.6g} mm")
            lines.append(f"与支撑面夹角 {geo['angle_to_support_a_deg']:.5g}° / {geo['angle_to_support_b_deg']:.5g}°")
        else:
            lines.append(f"轴向 / 径向退让 {geo['axial_setback_mm']:.6g} / {geo['radial_setback_mm']:.6g} mm")
            lines.append(f"半角 {geo['chamfer_angle_deg']:.5g}°，锥顶角 {geo['cone_included_angle_deg']:.5g}°")
        if f.get('context_face_ids') and not f.get('support_face_ids'):
            lines.append('支撑几何面 '+'、'.join(map(str,f['context_face_ids'])))
    if kind in ('counterbore','open_counterbore'):
        lines.append(f"大孔 Ø{geo['counterbore_diameter_mm']:.6g} × {geo['counterbore_depth_mm']:.6g} mm")
        lines.append(f"小孔 Ø{geo['pilot_diameter_mm']:.6g} × {geo['pilot_segment_length_mm']:.6g} mm")
        lines.append('总深 '+size([geo['total_depth_mm']]))
    if kind=='drill_point_blind_hole':
        lines.append('直壁深 '+size([geo['cylindrical_depth_mm']]))
        lines.append('至锥尖总深 '+size([geo['total_depth_to_tip_mm']]))
        lines.append(f"钻尖顶角 {geo['drill_point_angle_deg']:.5g}°")
    if kind in bores.BORE_TYPES:
        for j,segment in enumerate(geo.get('segments',[]),1):
            lines.append(f"轴向段 {j}　Ø{segment['diameter_mm']:.6g} × {segment['length_mm']:.6g} mm")
        for cone in geo.get('cones',[]):
            lines.append(f"锥段长 {cone['axial_length_mm']:.6g} mm，顶角 {cone['included_angle_deg']:.5g}°")
        for hole in geo.get('bores',[]):
            lines.append(f"Ø{hole['diameter_mm']:.6g} × {hole['axial_span_mm']:.6g} mm")
        if 'total_axial_depth_mm' in geo:
            lines.append('轴向总深 '+size([geo['total_axial_depth_mm']]))
    for key, label in [('diameter_mm','直径'), ('radius_mm','半径'), ('width_mm','宽'),
                       ('overall_length_mm','总长'), ('depth_mm','深度'), ('axial_span_mm','轴向跨度')]:
        v = geo.get(key)
        if isinstance(v, (float,int)) and not (key=='axial_span_mm' and v==geo.get('depth_mm')):
            lines.append(label+' '+size([v]))
    if (geo.get('bbox_mm') or {}).get('size'):
        lines.append('面组包围盒 '+size(geo['bbox_mm']['size']))
    if f.get('support_face_ids'):
        lines.append('辅助几何面 '+'、'.join(map(str, f['support_face_ids'])))
    if f.get('human_confirmation'):
        lines.append(f['human_confirmation'].get('statement','人工确认'))
    return dict(stage='raw' if status==RAW else 'current', id=f['id'], status=status,
                name=TYPES.get(kind, kind), faces=faces, detail='　·　'.join(lines),
                issues=[REASONS.get(i,i) for i in f.get('issues',[])])


def view(groups, names, raw_classes, surfaces, unmapped=()):
    """构造单套视图（正式结果或试验对照）的分组列表与逐面默认着色映射。

    参数：
        groups (list[dict]): 当前视图已有的特征组列表。
        names (dict[int, str]): 几何面号 -> 原始标签中文名。
        raw_classes (dict[int, str]): 几何面号 -> 左图原始着色类别键。
        surfaces (dict[int, str]): 几何面号 -> OCCT 曲面解析类型。
        unmapped (Iterable[int]): 缺少可靠 Situs 映射关系的几何面号集合。

    返回：
        dict: 包含排序并补齐未分组面后的 `groups`，以及前端双视窗着色所需的逐面字典。
    """
    # 同一几何面可能同时归属多个特征（共享面）；先按状态优先级排序，使总览着色优先呈现待复核状态
    order = ['needs_review','hole_label_rejected','human_confirmed',PASS,RAW]
    groups.sort(key=lambda g: order.index(g['status']))
    statuses, classes = {}, {}
    for g in groups:
        if g['stage']=='raw':
            continue
        for i in g['faces']:
            statuses.setdefault(i, g['status'])
            classes.setdefault(i, g['name'])
    surface_labels = {'Plane':'平面','Cylinder':'圆柱面','BSplineSurface':'B 样条曲面',
                      'Cone':'圆锥面','Sphere':'球面'}
    # 将未落入任何特征组的曲面逐面列为“未分组/未映射”条目，便于用户在三维视窗中点击核查
    for i, surface in surfaces.items():
        if i in statuses:
            continue
        statuses[i] = classes[i] = 'not_grouped'
        name = '未映射曲面' if i in unmapped else '未分组面'
        groups.append(dict(id=f'#{i}', stage='current', status='not_grouped', faces=[i], name=name,
                           detail=surface_labels.get(surface,surface)+'　·　原始 '+names[i]))
    return dict(groups=groups, raw_names=names, raw_face_classes=raw_classes,
                face_classes=classes, face_statuses=statuses)


def trial_view(data, runs, surfaces):
    """若存在对应零件的 AAGNet 试验对照文件（.aagnet.json 与 .profile.json），构造试验对照视图。

    参数：
        data (dict): 正式零件 JSON（用于核对源文件 SHA-256）。
        runs (Path): AAGNet 试验运行结果目录。
        surfaces (dict[int, str]): 零件全部几何面类型字典（用于校验映射完整性）。

    返回：
        dict | None: 试验对照视图字典；若无对照文件则返回 None。
    """
    name = data['source']['filename']
    raw_path = runs / (name+'.aagnet.json')
    profile = runs / (Path(name).stem+'.profile.json')
    if not raw_path.exists() or not profile.exists():
        return None
    raw, result = read(raw_path), read(profile)
    if not raw['source_sha256']==result['source_sha256']==data['source']['sha256']:
        raise ValueError(name)
    mapping = {f['aagnet_face_index']: f['geometry_face_id'] for f in result['faces']}
    if set(mapping.values())!=set(surfaces) or len(mapping)!=len(surfaces):
        raise ValueError('Incomplete trial mapping: '+name)
    names, colors, groups = {}, {}, []
    for f in raw['faces']:
        i = mapping[f['aagnet_face_index']]
        k = f['predicted_class']
        names[i] = TYPES.get(k,k)
        colors[i] = RAW if k!='stock' else 'stock_face'
    for f in raw['features']:
        groups.append(feature(f, [mapping[j] for j in f['aagnet_face_indices']], 'AAGNet 原始预测', RAW))
    for f in result['features']:
        groups.append(feature(f, f['geometry_face_ids'], 'AAGNet 几何约束修正', f['status']))
    return view(groups, names, colors, surfaces)


def model(data, cache, runs):
    """汇总单件零件的网格、面号映射、包围盒、正式视图与可选 AAGNet 试验视图。

    参数：
        data (dict): 正式零件 JSON。
        cache (Path): 预生成的三维显示网格缓存文件路径。
        runs (Path): AAGNet 试验对照目录。

    返回：
        dict: 将作为 `<script type="application/json" id="partN">` 嵌入 HTML 的单件数据包。
    """
    saved = read(cache)
    prod = data['manufacturing']
    mapping = prod['face_mapping']
    situs = {v:int(k) for k,v in mapping['analysis_situs_to_geometry'].items()}
    surfaces = {f['id']:f['surface_type'] for f in data['faces']}
    unmatched = surfaces.keys()-situs.keys()
    names, colors = {}, {}
    for i in surfaces:
        tags = [COMMANDS[k] for k,v in prod['candidate_face_ids'].items() if i in v]
        names[i] = '、'.join(tags) if tags else ('无可靠映射' if i in unmatched else '无候选')
        colors[i] = 'candidate' if tags else 'no_candidate'
    groups = []
    for f in prod['features']:
        family = f.get('rule_family')
        source = {'bore':'孔结构几何校验', 'bevel':'倒角几何校验'}.get(family)
        if f['status']=='human_confirmed':
            source = '人工确认'
        elif not source:
            source = 'Analysis Situs · '+COMMANDS[f['source_command']]+'识别'
        status = PASS if f['status']=='validated_simple_geometry' else f['status']
        group = feature(f, f['face_ids'], source, status)
        if family:
            group['family'] = family
        if f['type'].startswith('countersunk') or f['type']=='conical_chamfer':
            group['issues'].append('圆锥过渡的实际用途需结合图纸确认。')
        groups.append(group)
    formal = view(groups, names, colors, surfaces, unmatched)
    return dict(name=data['source']['filename'], mesh=saved['mesh'], face_situs=situs,
                dimensions=data['overall']['axis_aligned_bbox_mm']['size'],
                unmatched={COMMANDS[k]:v for k,v in mapping['unmapped_candidates'].items() if v},
                excluded={COMMANDS[k]:v for k,v in prod['candidate_faces_not_grouped'].items() if v},
                formal=formal, checked=prod['geometry_rules']['status']=='completed',
                trial=trial_view(data,runs,surfaces))


def encode(obj):
    """将对象序列化为紧凑 JSON 并转义 `<`，防止内嵌至 `<script>` 标签时提前闭合标签。"""
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',',':')).replace('<',r'\u003c')


def generate(results, runs, output, title):
    """组装全部零件目录与数据包，内嵌共享 CSS/JS 并写出单文件离线批量复核网页。

    参数：
        results (list[tuple[dict, Path]]): `prepare()` 返回的零件数据与网格缓存列表。
        runs (Path): 可选的 AAGNet 试验结果目录。
        output (Path): 输出 HTML 文件路径。
        title (str): 页面主标题。
    """
    index, payload = [], []
    totals = Counter()
    for n,(data,cache) in enumerate(results):
        item = model(data,cache,runs)
        counts = Counter(g['status'] for g in item['formal']['groups'] if g['stage']=='current')
        bevels = sum(g.get('family')=='bevel' for g in item['formal']['groups'])
        holes = sum(g.get('family')=='bore' for g in item['formal']['groups'])
        totals.update(counts)
        index.append(dict(name=item['name'], pending=counts['needs_review'], trial=bool(item['trial']),
                          unmapped=bool(item['unmatched']), bevel=bevels, bore=holes))
        payload.append(f'<script type="application/json" id="part{n}">{encode(item)}</script>')
    def resource(name):
        return (HERE/name).read_text(encoding='utf-8')
    title = html.escape(title)
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{resource('feature_review.css')}
header small{{margin-left:auto;color:#c2d3ea;white-space:nowrap}}
.models{{border:1px solid var(--line)}}
#find{{width:155px;min-width:0}} #filter{{flex:0 1 160px}}
#part{{flex:2 1 265px;font-weight:600}} #stage{{flex:0 1 190px;color:#164da6}}
#summary{{display:flex;align-items:center;gap:5px 18px;flex-wrap:wrap;padding:10px 3px 0;color:var(--muted);font-size:13px}}
#summary b{{font-size:15px;color:var(--ink)}} .tabs{{flex-wrap:wrap}}
.tabs button{{min-width:68px}} .pick button{{padding:1px 5px;margin:2px}}
.hit{{color:var(--blue)}} .pick b{{display:block;margin-bottom:3px}}
.pick div{{max-height:115px;overflow:auto}} .review{{margin-top:9px}}
#extra{{overflow-wrap:anywhere}} #extra summary{{color:#935708;font-size:14px}}
.bar .overview{{color:var(--blue)}} .row code{{min-width:44px}}
@media(max-width:650px){{header small{{display:none}} #find{{flex:1}}}}
</style></head><body><header><div class="wide">
<svg viewBox="0 0 34 38" fill="none" stroke="#92c6ff" stroke-linejoin="round" stroke-width="1.9">
<path d="M17 2 32 10.5 17 19 2 10.5Z" fill="#3777dd"/><path d="M2 10.5v17L17 36V19Z" fill="#24528c"/>
<path d="M17 19v17l15-8.5v-17Z" fill="#153762"/><path d="m9.5 6.3 15 8.5v17" stroke="#fff"/></svg>
<h1>{title}</h1><small>离线复核　/　只读</small></div></header>
<main class="wide"><div class="stats"><span>正式结果 <b>{len(index)}</b> 件</span>
<span class="pending">待复核 <b>{totals['needs_review']}</b> 组</span>
<span class="passed">几何通过 <b>{totals[PASS]}</b> 组</span>
<span>人工确认 <b>{totals['human_confirmed']}</b> 组</span>
<span>其中孔结构 <b>{sum(i['bore'] for i in index)}</b> 组</span>
<span>其中倒角 <b>{sum(i['bevel'] for i in index)}</b> 组</span>
<span>另有 AAGNet 对照 <b>{sum(i['trial'] for i in index)}</b> 件</span></div>
<div class="bar box models"><input type="search" id="find" placeholder="搜索零件名" aria-label="搜索零件名">
<select id="filter" aria-label="筛选零件"></select><button id="back">上一件</button>
<select id="part" aria-label="零件"></select><button id="forward">下一件</button>
<select id="stage" aria-label="复核来源"><option value="formal">正式结果 · 几何判定</option>
<option value="trial">试验对照 · AAGNet</option></select></div>
<div id="summary"></div><div id="mount"></div><details id="extra" hidden></details>
<details><summary>复核说明与编号</summary>
<p>正式结果直接读取本批 JSON。F 编号与文件中的特征记录一一对应。「孔结构」和「倒角」是几何通过组的筛选入口，已计入通过数。孔结构包含盲孔和复合孔，普通通孔可在「通过」中查找。组合孔中已归属的圆锥面不会重复计为倒角。</p>
<p>选择未分组面时，两侧用亮紫色和面号引线标出同一个几何面。未映射的 Situs 面号不作推测。</p>
<p>正式结果左图为本次提取的 Analysis Situs 原始候选面，右图为 JSON 中的 F 组。试验对照使用原始 P 组和修正后 C 组，单独统计。不同前缀的相同序号没有对应关系。</p>
<p>点击面查看标签，按 # 加几何面号搜索可列出所有关联组。共享面按待复核优先着色。选中组时，左图显示关联原始组或对应面，浅色高亮可透过遮挡查看。灰色未分组面不计入特征组。几何通过仍需结合图纸核对公差。页面不写回 JSON。</p></details>
</main><template id="template">{review_panel(0, True, False)}</template>
<script type="application/json" id="viewer-data">[]</script>
<script type="application/json" id="review-labels">{encode(TYPES)}</script>
<script type="application/json" id="catalog">{encode(index)}</script>
{''.join(payload)}<script>{resource('feature_review.js')}
{resource('batch_review.js')}</script></body></html>"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page,encoding='utf-8')
    print(output, len(index), totals)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--title',default='STEP 零件 · 三维特征复核')
    parser.add_argument('--cache',type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        results = prepare(args.batch, args.cache or Path(tmp))
        generate(results, ROOT/'work/runs'/args.batch.name/'current', args.output, args.title)
