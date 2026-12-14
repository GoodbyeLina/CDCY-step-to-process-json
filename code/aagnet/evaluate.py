"""在隔离目录下对原始 10 件参考模型运行 AAGNet 评估，并生成离线三维复核网页。

模块职责：
    1. 调度隔离环境中的 `infer.py` 完成（或复用）10 件基准 STEP 零件的 AAGNet 推理；
    2. 通过解析几何签名与邻接图一致性，将 AAGNet 面索引精确映射到 OCP 几何面号与 Analysis Situs 面号；
    3. 在已知人工确认特征与现有程序自动验证特征上计算大类与面组一致率（不改动任何生产 JSON）；
    4. 提供复核网页共享组件（`preview_mesh`、`review_panel`、`report` 及中文标签词典），
       生成内嵌 CSS/JS 与三维网格数据的单文件离线 HTML 报告。

输入：
    - `data/output/batch/人工核对清单.md`：原始 10 件评估模型清单。
    - `data/raw/2026/7-1/*.STEP` 与 `data/output/batch/models/*.json`：只读原始模型及参考特征。
    - `--python`：AAGNet 推理专用解释器路径；`--reuse-predictions`：是否复用已有推理 JSON。

输出：
    - `<output>/models/*.aagnet.json`：附带面映射、预览网格与对比明细的试验 JSON。
    - `<output>/summary.json`：汇总指标与生产文件 SHA-256 完整性记录。
    - `<output>/report.html`：可离线打开的双视窗三维特征复核报告。
"""
import argparse
import html
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code'))
from extract_step import read_pmi,mapped
from step_features import signature
from OCP.TopAbs import TopAbs_FACE
from OCP.TopoDS import TopoDS
from aagnet.common import sha,read,write,unique_mapping


def preview_mesh(shape,faces):
    """为离线三维复核网页生成轻量三角显示网格（所有数值判定均基于解析 B-Rep，不用此网格）。

    参数：
        shape (TopoDS_Shape): 已导入的 OCCT 实体形状。
        faces (TopTools_IndexedMapOfShape): 按 1-based 几何面号索引的面集合。

    返回：
        list[dict]: 逐面顶点数组与 0-based 三角形索引列表（每项带 `geometry_face_id`）。
    """
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRep import BRep_Tool
    from OCP.TopLoc import TopLoc_Location
    # 线偏转 0.25mm、角偏转 0.35rad，在控制单文件 HTML 体积的前提下保证曲面轮廓可读
    BRepMesh_IncrementalMesh(shape,0.25,False,0.35,True).Perform()
    result = []
    for i in range(1,faces.Extent()+1):
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(TopoDS.Face_s(faces.FindKey(i)),location)
        if triangulation is None:
            continue
        # 必须应用面自带的 TopLoc_Location 局部变换，否则装配体或变换面顶点会错位
        transform = location.Transformation()
        points = []
        for j in range(1,triangulation.NbNodes()+1):
            p = triangulation.Node(j).Transformed(transform)
            points.append([round(p.X(),5),round(p.Y(),5),round(p.Z(),5)])
        # OCCT 三角形顶点索引为 1-based，转为前端使用的 0-based 索引
        triangles = [[v-1 for v in triangulation.Triangle(j).Get()] for j in range(1,triangulation.NbTriangles()+1)]
        result.append({'geometry_face_id':i,'vertices':points,'triangles':triangles})
    return result

# 特征大类对应表（仅用于评估口径对齐，不代表加工工艺等价）。
# 特别注意：MFInstSeg 中的 circular_through_slot 是开口半圆槽，而非本项目的封闭长圆通槽，
# 因此严禁按名称直接映射。
CLASS_MAP = {'through_hole':'through_hole','flat_bottom_blind_hole':'blind_hole',
             'drill_point_blind_hole':'blind_hole','internal_fillet':'round',
             'external_fillet':'round','conical_chamfer':'chamfer'}
# 各类加工特征、几何结构与模型类别的中文显示名称（同时注入复核网页前端）
TYPE_ZH = {'through_hole':'圆通孔','internal_fillet':'内圆角','external_fillet':'外圆角',
           'conical_chamfer':'圆锥倒角','planar_chamfer':'平面倒角','counterbore':'完整沉孔','open_counterbore':'开口沉孔',
           'external_cylindrical_flange':'凸缘外圆','drill_point_blind_hole':'钻尖锥底盲孔',
           'through_obround_slot':'长圆通槽','cylindrical_shaft_segment':'圆柱轴段'}
TYPE_ZH.update(rectangular_pocket='矩形口袋',rectangular_through_slot='矩形通槽',
    open_rectangular_step='开口矩形台阶/槽',prismatic_pocket='多边形直壁口袋',
    open_prismatic_step='开口直壁台阶',complex_prismatic_cavity='多层直壁型腔',
    multi_step_through_hole='多级阶梯通孔',multi_step_flat_bottom_blind_hole='多级平底盲孔',
    stepped_drill_point_blind_hole='阶梯孔与钻尖盲孔组合',countersunk_through_hole='锥形沉头通孔',
    countersunk_blind_hole='锥形沉头盲孔',intersecting_hole_network='交叉通孔组合')
TYPE_ZH.update(outer_profile='外轮廓', through_hole='贯通孔', blind_hole='盲孔',
               unresolved_hole_candidate='未定孔候选', external_cylinder='外圆柱面',
               triangular_through_slot='三角形通槽', circular_through_slot='圆形通槽',
               chamfer='倒角', round='圆角', stock='毛坯面')
# 特征复核状态码对应的中文文案
STATUS_ZH = {'geometry_checks_passed':'几何检查通过（试验）','needs_review':'待人工复核',
             'hole_label_rejected':'孔标签已拒绝，外圆用途待复核','raw_neural_prediction':'原始网络建议'}
# 孔类与通用几何约束保留复核原因的中文说明
REASON_ZH = {'non_hole_feature_not_validated_by_these_constraints':'本轮未验证该非孔特征',
             'no_verified_inner_cylindrical_wall':'缺少可验证的内圆柱孔壁',
             'coaxial_diameter_step_requires_compound_feature_review':'存在同轴变径台阶，需按复合特征核对',
             'outer_material_side_disagrees_with_hole':'内外采样证明是外圆，拒绝孔标签',
             'blind_bottom_not_an_exclusive_complete_disk':'盲孔底面不是该孔独占的完整圆盘',
             'incomplete_or_intersected_cylinder_wall':'圆柱壁不完整或与其他结构相交',
             'non_circular_wall_boundary':'孔壁有非圆形边界','end_ring_not_complete':'端部圆周不完整',
             'end_condition_unresolved':'端部开闭状态未确定',
             'not_a_simple_open_or_flat_bottom_hole':'不能验证为简单通孔或平底盲孔',
             'wall_boundary_not_at_axial_end':'边界未位于推定轴向端部'}
# 圆角/倒角几何规则拒绝原因的中文说明
FINISH_REASON_ZH={
    'Full cylinder is not a two-support fillet':'完整圆柱不能直接当作两侧相切的圆角',
    'Fillet needs two distinct tangent longitudinal supports':'未找到两个不同的、沿轴向相切的支撑面',
    'Fillet support sweep is ambiguous or unsupported':'两侧支撑对应的圆弧范围有歧义或超出规则范围',
    'Fillet tangent rails do not overlap axially':'两条相切边界在轴向没有共同范围',
    'Fillet area disagrees with its tangent rails and axial range':'曲面面积与相切边界、轴向范围不一致',
    'Cylinder patch extends outside the tangent fillet sector':'圆柱面超出两条相切边界之间的圆弧区域',
    'Planar bevel lacks a unique pair of bounded supporting rails':'没有唯一、满足边界与支撑范围要求的倒角两侧支撑面',
    'Chamfer is an incomplete or irregular conical strip':'圆锥条带存在不规则裁剪，当前规则不能完整验证',
    'Conical bevel needs an axial cylinder and perpendicular planar rim':'缺少对应的同轴圆柱或垂直平面边界',
    'Face normal/material side check failed':'曲面法向与实体内外采样检查未通过'}


def compare(data,prediction,source):
    """完成跨引擎面号映射，并将预测结果与已知参考特征逐项比对。

    参数：
        data (dict): 生产批次生成的参考零件 JSON（含人工确认与自动验证特征）。
        prediction (dict): AAGNet 原始预测或几何约束后的试验结果字典（本函数会就地补充映射、网格与比对明细）。
        source (Path): 原始 STEP 文件路径，用于校验哈希并重新生成显示网格与解析面签名。

    返回：
        list[dict]: 逐条已知参考特征的比对结果行（包含逐面预测、完全匹配标志与最佳 IoU）。
    """
    if sha(source)!=data['source']['sha256'] or prediction['source_sha256']!=data['source']['sha256']:
        raise ValueError('Source hash does not match the reference or prediction')
    applied = data['manufacturing']['review_application']
    if sha(ROOT/'data/reviews'/applied['review_file'])!=applied['sha256']:
        raise ValueError('Reference review changed since production extraction')
    with tempfile.TemporaryDirectory(prefix='cdcy-aagnet-map-') as temp:
        local = Path(temp)/'input.step'; shutil.copyfile(source,local)
        _,shape = read_pmi(local,with_shape=True); faces = mapped(shape,TopAbs_FACE)
        ref = {i:signature(TopoDS.Face_s(faces.FindKey(i))) for i in range(1,faces.Extent()+1)}
        mapping = unique_mapping({f['aagnet_face_index']:f['signature'] for f in prediction['faces']},ref)
        prediction['preview_mesh'] = preview_mesh(shape,faces)
    # 参考 JSON 由同一维护版 XDE 提取器生成，面数与无向面邻接对必须完全一致，防止跨引擎错配
    if len(ref)!=len(data['faces']):
        raise ValueError('Reference topology face count changed')
    graph_pairs = {tuple(sorted((mapping[a],mapping[b]))) for a,b in zip(*prediction['graph_edges']) if a!=b}
    reference_pairs = {tuple(sorted((f['id'],j))) for f in data['faces'] for j in f['adjacent_face_ids'] if f['id']!=j}
    if graph_pairs!=reference_pairs:
        raise ValueError('Cross-engine mapped adjacency disagrees')
    inverse_situs = {v:int(k) for k,v in data['manufacturing']['face_mapping']['analysis_situs_to_geometry'].items()}
    for f in prediction['faces']:
        f['geometry_face_id'] = mapping[f['aagnet_face_index']]
        f['analysis_situs_face_id'] = inverse_situs.get(f['geometry_face_id'])
    for f in prediction['features']:
        f['geometry_face_ids'] = sorted(mapping[i] for i in f['aagnet_face_indices'])
        f['analysis_situs_face_ids'] = sorted(inverse_situs[i] for i in f['geometry_face_ids'] if i in inverse_situs)
    lookup = {f['geometry_face_id']:f for f in prediction['faces']}
    rows = []
    for f in data['manufacturing']['features']:
        if f['status'] not in ('human_confirmed','validated_simple_geometry'):
            continue
        expected = CLASS_MAP.get(f['type'])
        ids = set(f['face_ids'])
        # 平底盲孔在 MFInstSeg 口径下包含底面，因此将参考记录中的辅助底面并入比对集合
        if f['type']=='flat_bottom_blind_hole':
            ids.update(f['support_face_ids'])
        overlapping = [p for p in prediction['features'] if ids & set(p['geometry_face_ids'])]
        exact = [p for p in overlapping if set(p['geometry_face_ids'])==ids]
        iou = lambda p:len(ids & set(p['geometry_face_ids']))/len(ids | set(p['geometry_face_ids']))
        rows.append({'reference_id':f['id'],'reference_type':f['type'],'reference_status':f['status'],
                     'geometry_face_ids':sorted(ids),'analysis_situs_face_ids':sorted(inverse_situs[i] for i in ids if i in inverse_situs),
                     'expected_broad_class':expected,
                     'evaluation_scope':'broad_class_and_instance' if expected else 'no_direct_dataset_class; descriptive_only',
                     'face_predictions':[{ 'geometry_face_id':i,'analysis_situs_face_id':inverse_situs.get(i),
                         'class':lookup[i]['predicted_class'],'score':lookup[i].get('decision_score',lookup[i]['top3'][0]['score']),
                         'decision_source':lookup[i].get('decision_source','neural_prediction')} for i in sorted(ids)],
                     'face_correct':sum(lookup[i]['predicted_class']==expected for i in ids) if expected else None,
                     'face_total':len(ids) if expected else None,
                     'exact_group_match':bool(exact) if expected else None,
                     'exact_group_and_class_match':any(p.get('broad_class',p['class'])==expected for p in exact) if expected else None,
                     'geometry_checked_match':any(p.get('broad_class',p['class'])==expected and p.get('status')=='geometry_checks_passed' for p in exact) if expected else None,
                     'matching_group_statuses':[p.get('status','raw_neural_prediction') for p in exact],
                     'best_instance_iou':max(map(iou,overlapping),default=0) if expected else None,
                     'overlapping_predictions':[{'id':p['id'],'class':p['class'],
                         'analysis_situs_face_ids':p['analysis_situs_face_ids'],'iou':iou(p)} for p in overlapping]})
    prediction['face_mapping'] = {'method':'reciprocal unique analytic geometry signatures plus exact adjacency',
                                  'mapped_faces':len(mapping),'aagnet_index_to_geometry':mapping}
    prediction['reference_sha256'] = sha(ROOT/'data/output/batch/models'/(source.name+'.json'))
    prediction['comparison'] = rows
    return rows


def metrics(rows):
    """汇总已知参考特征上的面级一致率与实例组完全匹配数。

    参数：
        rows (list[dict]): `compare()` 返回的比对明细列表（通常按参考来源过滤后传入）。

    返回：
        dict: 包含可映射特征数、逐面一致率、完全匹配组数与通过几何检查组数的指标字典。
    """
    supported = [r for r in rows if r['expected_broad_class']]
    total = sum(r['face_total'] for r in supported)
    correct = sum(r['face_correct'] for r in supported)
    return {'known_features':len(rows),'class_mappable_features':len(supported),
            'no_direct_class_features':len(rows)-len(supported),
            'known_face_evaluations':total,'matching_face_evaluations':correct,
            'face_agreement':correct/total if total else None,
            'exact_group_matches':sum(r['exact_group_match'] for r in supported),
            'exact_group_and_class_matches':sum(r['exact_group_and_class_match'] for r in supported),
            'geometry_checked_matches':sum(bool(r.get('geometry_checked_match')) for r in supported),
            'interpretation':'Agreement/recall on known partial references only; not whole-part accuracy or precision.'}


def viewer_groups(model, prediction, baseline, previous):
    """组装三维复核视窗右侧特征列表与下拉框所需的全部分组数据。

    参数：
        model (dict): 汇总中单个模型的评估条目（含 `comparison` 参考特征列表）。
        prediction (dict): 当前阶段的预测/约束结果。
        baseline (dict | None): 原始 AAGNet 基线结果（单阶段评估时为 None）。
        previous (dict | None): 上一轮试验结果（用于多阶段对照，可为 None）。

    返回：
        list[dict]: 保持“参考组在前、当前组紧随其后”顺序的特征组列表，
        以保证报告表格里的定位按钮偏移量 `len(model["comparison"]) + ci` 精确对齐。
    """
    # 保持参考组在最前的索引偏移，表格里的“定位”按钮依赖该偏移量跳转到对应组
    groups = [dict(stage='reference', id=r['reference_id'], status='reference',
                   name=TYPE_ZH.get(r['reference_type'], r['reference_type']),
                   faces=r['geometry_face_ids']) for r in model['comparison']]
    for stage, result in [('current', prediction), ('raw', baseline), ('previous', previous)]:
        if result:
            for feature in result['features']:
                groups.append(dict(stage=stage, id=feature['id'],
                                   status=feature.get('status', 'raw_neural_prediction'),
                                   name=TYPE_ZH.get(feature['class'], feature['class']),
                                   faces=feature['geometry_face_ids'],
                                   issues=[REASON_ZH.get(k,k) for k in feature.get('issues', [])]))
    return groups


def review_panel(index, compare_stages, previous):
    """生成单个零件的三维复核交互面板 HTML 骨架（左侧视窗 + 右侧特征列表）。

    参数：
        index (int): 零件在当前页面中的序号，用于生成唯一 DOM ID。
        compare_stages (bool): True 时渲染左右双视窗对比；False 时仅渲染单视窗。
        previous (bool): 是否在着色模式下拉框中提供“上一轮面类别”选项。

    返回：
        str: 内嵌于报告或批量复核模板中的 HTML 片段。
    """
    original = ('<div class="pane"><h3 class="heading">AAGNet 原始预测</h3>'
                '<canvas aria-label="原始预测"></canvas><div class="legend"></div></div>'
                if compare_stages else '')
    title = '几何约束修正' if compare_stages else 'AAGNet 原始预测'
    status = '<option value="status">按验证状态</option>' if compare_stages else ''
    prev = '<option value="previous">上一轮面类别</option>' if previous else ''
    return f"""
    <div class="review" id="review{index}">
      <section class="box">
        <div class="bar">
          <select aria-label="着色和面组" class="groups" data-index="{index}">
            {status}<option value="">当前面类别</option>{prev}
          </select>
          <button class="primary locate">定位放大</button><button class="solo">仅看选中</button>
          <button class="front">正视</button><button class="reset">重置视角</button>
        </div>
        <div class="viewer">{original}
          <div class="pane"><h3 class="heading">{title}</h3>
            <canvas id="view{index}" aria-label="{title}"></canvas>
            <div class="legend" id="legend{index}"></div>
          </div>
        </div>
        <div class="foot">拖动旋转 · 滚轮缩放 · Shift + 拖动平移 · 点击面查看标签 · 浅色高亮表示遮挡</div>
        <div class="pick" id="pick{index}" aria-live="polite"></div>
      </section>
      <aside class="box"><h3>特征列表</h3>
        <div class="tabs"></div><input type="search" aria-label="查找特征" placeholder="查编号或类别">
        <div class="list"></div>
        <div class="nav"><button class="prev">← 上一组</button><span></span><button class="next">下一组 →</button></div>
      </aside>
    </div>"""


def report(summary,path):
    """将评估汇总与逐零件三维网格渲染为可离线打开的单文件 HTML 复核报告。

    参数：
        summary (dict): 评估汇总字典（兼容原始 AAGNet 评估及各阶段几何约束对照评估）。
        path (Path): 输出 HTML 文件路径。
    """
    esc = lambda v:html.escape(str(v))
    manual = summary['human_reference_metrics']; auto = summary['automatic_reference_metrics']
    css = Path(__file__).with_name('feature_review.css').read_text(encoding='utf-8')
    js = Path(__file__).with_name('feature_review.js').read_text(encoding='utf-8')
    title = esc(summary.get('title', 'AAGNet · MFInstSeg 特征复核'))
    counts = summary.get('constraint_status_counts', {})
    stats = [f'<span>成功处理 <b>{summary["successful_models"]}/{len(summary["models"])}</b> 件</span>']
    for key, label, style in [('needs_review','待复核','pending'),
                              ('geometry_checks_passed','几何通过','passed'),
                              ('hole_label_rejected','否决孔标签','bad')]:
        if counts:
            stats.append(f'<span class="{style}">{label} <b>{counts.get(key,0)}</b> 组</span>')
    content = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f'<title>{title}</title><style>{css}</style></head><body>',
        '<header><div class="wide"><svg viewBox="0 0 34 38" fill="none" stroke-linejoin="round" stroke-width="1.9"><path d="M17 2 32 10.5 17 19 2 10.5Z" fill="#3777dd" stroke="#92c6ff"/><path d="M2 10.5v17L17 36V19Z" fill="#24528c" stroke="#92c6ff"/><path d="M17 19v17l15-8.5v-17Z" fill="#153762" stroke="#92c6ff"/><path d="m9.5 6.3 15 8.5v17" stroke="#fff"/></svg>',
        f'<h1>{title}</h1></div></header><main class="wide">',
        '<div class="stats">'+''.join(stats)+'</div><details><summary>评估范围与参考对比</summary>',
        '<p class="note">独立试验，不覆盖生产 JSON。人工参考只覆盖已确认特征，并非整件完整标注。孔径、深度、公差不由本网络预测；分数是未经校准的模型输出。特征类别只作大类映射；无直接类别的结构不计入正确率。没有完整真值，不能计算全零件准确率或新增预测的精确率。</p>',
        f'<p>成功 {summary["successful_models"]}/{len(summary["models"])} 件；原模型、人工确认和生产 JSON 完整性：{esc(summary["production_integrity"])}</p>',
        '<p><b>编号说明：</b>F0001 = 原提取结果中的特征编号（参考）；P0001 = AAGNet 原始预测面组；C0001 = 几何约束后的候选/验证面组。字母表示结果来源，不表示特征种类、置信度或确认状态。数字仅为该零件、该次结果内的序号，重跑后可能变化；F0001、P0001、C0001 不保证对应。定位实体请使用模型名 + Situs 面号，确认状态看 status。</p>',
        '<h2>已知参考上的比较</h2><table><tr><th>参考来源</th><th>可比较特征</th><th>面类别一致</th><th>组成面完全相同</th><th>组成面及类别均一致</th><th>无直接类别</th></tr>']
    for name,m in [('人工确认',manual),('现有程序自动验证（不等于独立人工真值）',auto)]:
        content.append(f'<tr><td>{name}</td><td>{m["class_mappable_features"]}</td><td>{m["matching_face_evaluations"]}/{m["known_face_evaluations"]}</td><td>{m["exact_group_matches"]}</td><td>{m["exact_group_and_class_matches"]}</td><td>{m["no_direct_class_features"]}</td></tr>')
    content.append('</table>')
    if summary.get('extended_features_enabled'):
        content.append('<h2>本轮新增规则：槽腔与复杂孔</h2><p class="note">下列数量仅表示几何规则通过，没有完整独立人工真值。直壁多层型腔由逐层空腔校验的单元组成；单侧台阶有多个进入方向时不指定统一加工深度。完整圆锥孔口可以测量，但沉头紧固用途与去毛刺倒角意图仍需设计资料确认。本页只读，不保存复核意见。</p><table id="extended-metrics"><tr><th>结构</th><th>规则通过数量</th></tr>')
        for kind,count in summary.get('extended_prediction_counts',{}).items():
            content.append(f'<tr><td>{esc(TYPE_ZH.get(kind,kind))}</td><td>{count}</td></tr>')
        if not summary.get('extended_prediction_counts'):
            content.append('<tr><td colspan="2">本批没有新增结构满足完整规则；候选保留复核。规则的构造模型测试与本批真实零件结果分开记录。</td></tr>')
        content.append('</table>')
    if summary.get('review_reduction'):
        r=summary['review_reduction'];rate=r['net_group_reduction']/r['before_review_required_groups'] if r['before_review_required_groups'] else 0
        content.append(f'<h2>人工复核项变化</h2><p><b>需人工复核共 {r["before_review_required_groups"]} → {r["after_review_required_groups"]} 组，净减少 {r["net_group_reduction"]} 组（{rate:.1%}）。</b>其中 needs_review 为 {r["before_groups"]} → {r["after_groups"]} 组，另有 {r["after_rejected_hole_groups"]} 组已拒绝孔标签的外圆用途仍待确认。原常规待复核组中，{r["previous_groups_fully_geometry_checked"]}组的全部组成面通过了几何规则，{r["previous_groups_partly_geometry_checked"]}组部分通过；没有以删除未验证面来减少计数。needs_review 唯一面数 {r["before_unique_faces"]} → {r["after_unique_faces"]}。</p>')
        content.append('<table id="review-reduction"><tr><th>零件</th><th>上一轮需人工复核</th><th>本轮需人工复核</th><th>减少</th><th>本轮needs_review组</th><th>本轮外圆用途待确认组</th></tr>')
        for model in summary['models']:
            if model['state']!='success':continue
            r=model['review_reduction']
            content.append(f'<tr><td>{esc(model["source_filename"])}</td><td>{r["before_review_required_groups"]}</td><td>{r["after_review_required_groups"]}</td><td>{r["net_group_reduction"]}</td><td>{r["after_groups"]}</td><td>{r["after_rejected_hole_groups"]}</td></tr>')
        content.append('</table><p>以上是本试验规则下的复核队列减少量，不是实测人工工时或全零件准确率；没有完整人工标注的新倒角应先抽检。</p>')
        content.append('<h2>本轮圆角与倒角结果</h2><table id="finishing-metrics"><tr><th>结构</th><th>几何规则通过</th><th>已有人工参考</th><th>参考面组、类型和尺寸均一致且检查通过</th><th>没有独立人工参考</th></tr>')
        for kind,m in summary['finishing_reference_metrics'].items():
            count=summary['finishing_prediction_counts'].get(kind,0)
            content.append(f'<tr><td>{esc(TYPE_ZH[kind])}</td><td>{count}</td><td>{m["known_features"]}</td><td>{m["all_checks_matches"]}</td><td>{count-m["all_checks_matches"]}</td></tr>')
        content.append('</table><p>圆角要求两侧不同支撑面的G1相切、轴向重叠、圆弧范围、面积和实体朝向一致；同一圆柱的连通面片才组合。平面倒角要求唯一的两条支撑边界及完整中间条带，还要求退让量小于保留支撑面的宽度，避免将大主体面反认作倒角；非等距倒角保留两侧尺寸，不填C值。圆锥倒角要求同轴圆柱、平面边界及有限条带，按同一圆锥与尺寸范围合并分片。变半径、球面/环面过渡、复杂裁剪及不满足条件的结构保留复核。所有尺寸为几何计算，公差为空。</p>')
    if 'baseline_metrics' in summary:
        stage_title=summary.get('stage_comparison_title') or ('原始预测 → 几何约束 → 本轮组合' if summary.get('previous_metrics') else '原始预测 → 几何约束后')
        content.append(f'<h2>同一参考下：{stage_title}</h2><table><tr><th>对照</th><th>面类别一致</th><th>分组及类别一致</th><th>本轮其中通过几何检查</th></tr>')
        for key,label in [('human_reference_metrics','人工确认参考'),('automatic_reference_metrics','程序验证参考（非独立真值）')]:
            b=summary['baseline_metrics'][key]; a=summary[key]
            stages=[b]+([summary['previous_metrics'][key]] if summary.get('previous_metrics') else [])+[a]
            face_text=' → '.join(f'{m["matching_face_evaluations"]}/{m["known_face_evaluations"]}' for m in stages)
            group_text=' → '.join(f'{m["exact_group_and_class_matches"]}/{m["class_mappable_features"]}' for m in stages)
            content.append(f'<tr><td>{label}</td><td>{face_text}</td><td>{group_text}</td><td>{a["geometry_checked_matches"]}</td></tr>')
        safety=summary['known_external_surface_safety']
        content.append(f'</table><p>人工确认的凸缘外圆面被标为孔：{safety["before_hole_labels"]} → {safety["after_hole_labels"]}（共{safety["known_faces"]}面）。外圆只改为外圆柱面，不自动推断凸缘/轴段。原始预测文件完整性：{esc(summary["baseline_integrity"])}。</p><p class="note">本轮没有重新训练网络。对同一原始预测进行几何约束重跑；约束算法不读取人工特征答案。“候选组匹配”与“几何检查通过”分开统计。仍待复核的候选即使分组一致也不自动通过；本批次用于开发，不能替代新的独立测试集。</p>')
        if 'constraint_status_counts' in summary:
            counts=summary['constraint_status_counts']
            content.append(f'<p>当前试验输出：{counts.get("geometry_checks_passed",0)}个特征通过几何检查，{counts.get("needs_review",0)}组仍待复核，{counts.get("hole_label_rejected",0)}组已拒绝孔标签。特征合并或拆分会改变组数，需同时检查逐面验证状态。</p>')
    if 'compound_reference_metrics' in summary:
        compound_title='复合孔结构回归检查' if summary.get('edge_finishing_enabled') else '本轮新增：复合孔结构检查'
        content.append(f'<h2>{compound_title}</h2><p>以下按完整结构类型单独比较，不混入上方 MFInstSeg 大类分数。算法从几何搜索，识别结束后才读取人工参考。尺寸是本轮几何计算与旧结果几何计算的一致性，并非独立测量或设计公差。开口沉孔允许共用台阶底面作为上下文，不将共用面归属给任何一个孔。</p><table><tr><th>结构</th><th>已知人工参考</th><th>面组和结构类型一致</th><th>尺寸、角色、上下文及几何检查全部通过</th><th>本轮共输出</th></tr>')
        for kind,m in summary['compound_reference_metrics'].items():
            content.append(f'<tr><td>{esc(TYPE_ZH[kind])}</td><td>{m["known_features"]}</td><td>{m["exact_structure_and_group_matches"]}</td><td>{m["all_checks_matches"]}</td><td>{summary["compound_prediction_counts"].get(kind,0)}</td></tr>')
        scope=('新增规则仅支持已验证的直壁型腔、多级孔、完整沉头孔与贯通交叉孔；曲面型腔、盲支孔、复杂裁剪仍保留复核。' if summary.get('extended_features_enabled') else
               '复杂相交孔、多级变径孔、沉孔叠加钻尖等未支持情形保留人工复核；')
        content.append(f'</table><p>上一轮试验完整性：{esc(summary["previous_integrity"])}。{scope}本轮没有提升为生产结果。</p>')
        before=summary['previous_constraint_status_counts'];after=summary['constraint_status_counts']
        preserve_text='上一轮已验证面仍须通过本轮校验；如重组为完整结构，单独记录重组关系。' if summary.get('extended_features_enabled') else '上一轮全部已通过的孔面组及尺寸保持不变。'
        content.append(f'<p>上一轮 → 本轮：通过几何检查的特征 {before.get("geometry_checks_passed",0)} → {after.get("geometry_checks_passed",0)}；待复核面组 {before.get("needs_review",0)} → {after.get("needs_review",0)}。{preserve_text}</p>' if summary.get('edge_finishing_enabled') else f'<p>上一轮 → 本轮：通过几何检查的孔特征 {before.get("geometry_checks_passed",0)} → {after.get("geometry_checks_passed",0)}；待复核面组 {before.get("needs_review",0)} → {after.get("needs_review",0)}。</p>')
    content.append('</details><h2>逐零件复核</h2>')
    viewer_data = []
    for model_index,model in enumerate(summary['models']):
        content.append(f'<details open><summary>{esc(model["source_filename"])}</summary>')
        if model['state']!='success':
            content.append(f'<p class="bad">{esc(model["error"])}</p></details>'); continue
        content.append(f'<p>面映射 {model["mapped_faces"]} 个；预测实例 {model["predicted_instances"]} 个；<a href="models/{esc(model["output_filename"])}">查看试验 JSON</a></p>')
        prediction = read(path.parent/'models'/model['output_filename'])
        baseline_prediction = read(model['baseline_file']) if model.get('baseline_file') else None
        previous_prediction=read(model['previous_file']) if model.get('previous_file') else None
        statuses={i:f.get('status','raw_neural_prediction') for f in prediction['features'] for i in f['geometry_face_ids']}
        viewer_data.append({'index':model_index,'mesh':prediction['preview_mesh'],
            'face_classes':{f['geometry_face_id']:f['predicted_class'] for f in prediction['faces']},
            'raw_face_classes':{f['geometry_face_id']:f['predicted_class'] for f in (baseline_prediction or prediction)['faces']},
            'previous_face_classes':{f['geometry_face_id']:f['predicted_class'] for f in (previous_prediction or prediction)['faces']},
            'face_situs':{f['geometry_face_id']:f['analysis_situs_face_id'] for f in prediction['faces']},
            'face_statuses':{f['geometry_face_id']:statuses.get(f['geometry_face_id'],'not_grouped') for f in prediction['faces']},
            'groups':viewer_groups(model, prediction, baseline_prediction, previous_prediction)})
        content.append(review_panel(model_index, bool(baseline_prediction), bool(previous_prediction)))
        content.append('<table><tr><th>参考特征</th><th>来源</th><th>Situs 面号</th><th>参考大类</th><th>逐面当前类别：面号 / 类别 / 神经分数</th><th>原始分组及类别</th><th>当前分组、类别与复核状态</th></tr>')
        baseline_rows={r['reference_id']:r for r in model.get('baseline_comparison',model['comparison'])}
        for r in model['comparison']:
            expected = r['expected_broad_class']
            verdict = '无直接类别，未计分' if not expected else ('完全一致' if r['exact_group_and_class_match'] else f'不一致；最佳组成面 IoU {r["best_instance_iou"]:.2f}')
            preds = '<br>'.join(esc(f'{p["analysis_situs_face_id"]} / {p["class"]} / '+('—' if p['score'] is None else f'{p["score"]:.3f}')) for p in r['face_predictions'])
            before=baseline_rows[r['reference_id']]
            original='无直接类别，未计分' if not expected else '一致' if before['exact_group_and_class_match'] else '不一致'
            states=', '.join(STATUS_ZH.get(s,s) for s in r.get('matching_group_statuses',[])) or '待核对'
            content.append(f'<tr><td>{esc(r["reference_id"])} {esc(TYPE_ZH.get(r["reference_type"],r["reference_type"]))}</td><td>{"人工确认" if r["reference_status"]=="human_confirmed" else "程序验证"}</td><td>{esc(r["analysis_situs_face_ids"])}</td><td>{esc(expected or "—")}</td><td>{preds}</td><td>{esc(original)}</td><td>{esc(verdict)}<br>{esc(states)}</td></tr>')
        content.append('</table>')
        if model.get('compound_comparison'):
            content.append('<h3>复合孔分组与计算尺寸</h3><table><tr><th>参考 → 当前</th><th>Situs 组成面 / 角色</th><th>关联底面（不归属）</th><th>计算值 / 参考值</th><th>结论</th></tr>')
            dimensions_zh={'diameter_mm':'孔径 mm','cylindrical_depth_mm':'圆柱段深度 mm','drill_point_angle_deg':'钻尖全角 °','drill_point_height_mm':'钻尖高度 mm','total_depth_to_tip_mm':'到尖总深 mm','pilot_diameter_mm':'小孔直径 mm','counterbore_diameter_mm':'沉孔直径 mm','counterbore_depth_mm':'沉孔深度 mm','pilot_segment_length_mm':'小孔段长度 mm','total_depth_mm':'总轴向深度 mm'}
            situs={int(k):v for k,v in viewer_data[-1]['face_situs'].items()}
            by_id={f['id']:f for f in prediction['features']}
            for row in model['compound_comparison']:
                p=by_id.get(row['candidate_id'],{})
                dim='<br>'.join(f'{esc(dimensions_zh[k])}: '+('—' if v['computed'] is None else f'{v["computed"]:.6g}')+f' / {v["reference"]:.6g}' for k,v in row['dimensions'].items())
                roles={k:[situs.get(i) for i in ids] for k,ids in p.get('component_roles',{}).items()}
                face_ids=[situs.get(i) for i in row['geometry_face_ids']]
                context_ids=[situs.get(i) for i in row['context_face_ids']]
                content.append(f'<tr><td>{esc(row["reference_id"])} → {esc(row["candidate_id"] or "未找到")}<br>{esc(TYPE_ZH[row["reference_type"]])}</td><td>{esc(face_ids)}<br>{esc(roles)}</td><td>{esc(context_ids)}</td><td>{dim}</td><td>{"全部一致，几何检查通过" if row["all_checks_match"] else "存在差异，需复核"}<br>公差：未提供</td></tr>')
            content.append('</table>')
        if 'constraints' in prediction:
            if summary.get('extended_features_enabled'):
                from aagnet.bores import BORE_TYPES
                from aagnet.prismatic import PRISMATIC_TYPES
                added=[(i,p) for i,p in enumerate(prediction['features']) if p.get('structure_type') in BORE_TYPES|PRISMATIC_TYPES]
                content.append('<details open><summary>新增槽腔 / 复杂孔结构与尺寸</summary><table class="extended-table"><tr><th>定位 / 编号</th><th>结构 / Situs面号</th><th>几何尺寸与结构</th><th>状态</th></tr>')
                if not added:content.append('<tr><td colspan="4">本件没有新增结构满足完整规则，不能据此认定不存在这些特征。</td></tr>')
                for ci,p in added:
                    g=p['geometry'];dims=[]
                    for key,label in [('depth_mm','深度'),('length_mm','长'),('width_mm','宽'),('through_depth_mm','贯通深度'),('total_axial_depth_mm','总轴向深度')]:
                        if key in g:dims.append(f'{label}：'+('需选择进入方向' if g[key] is None else f'{g[key]:.6g} mm'))
                    rect=g.get('rectangular_dimensions')
                    if rect:dims.append(f'底面 {rect["length_mm"]:.6g} × {rect["width_mm"]:.6g} mm')
                    for segment in g.get('segments',[]):dims.append(f'圆柱段 Φ{segment["diameter_mm"]:.6g} × {segment["length_mm"]:.6g} mm')
                    for cone in g.get('cones',[]):dims.append(f'圆锥直径 {cone["diameters_mm"]} mm；轴向长 {cone["axial_length_mm"]:.6g} mm；顶角 {cone["included_angle_deg"]:.6g}°')
                    for bore in g.get('bores',[]):dims.append(f'孔 Φ{bore["diameter_mm"]:.6g}；轴向范围 {bore["axial_span_mm"]:.6g} mm；轴向 {bore["axis_direction"]}')
                    for cell in g.get('cells',[]):dims.append(f'底面标高 {cell["floor_level_mm"]:.6g} mm；本层深 {cell["depth_mm"]:.6g} mm；底面积 {cell["floor_area_mm2"]:.6g} mm²')
                    for view in g.get('orientation_alternatives',[]):
                        if 'opening_direction' in view:dims.append(f'可进入方向 {view["opening_direction"]}；该方向深度 {view["depth_mm"]:.6g} mm')
                        else:dims.append(f'可贯通方向 {view["axis_direction"]}；该方向贯通深度 {view["through_depth_mm"]:.6g} mm')
                    for view in g.get('alternative_step_views',[]):
                        dims.append('也可按开口台阶/有底槽解释；该进入方向深度：'+('未指定' if view['depth_mm'] is None else f'{view["depth_mm"]:.6g} mm'))
                    dim_html='<br>'.join(esc(d) for d in dims)
                    content.append(f'<tr><td><button class="group-pick" data-viewer="{model_index}" data-group="{len(model["comparison"])+ci}">定位</button> {esc(p["id"])}</td><td>{esc(TYPE_ZH.get(p["class"],p["class"]))}<br>{esc(p["analysis_situs_face_ids"])}</td><td>{dim_html}<br>公差：未提供</td><td>几何检查通过；无完整独立人工标注</td></tr>')
                content.append('</table></details>')
            finishing=[(i,f) for i,f in enumerate(prediction['features']) if f.get('structure_type') in ('internal_fillet','external_fillet','planar_chamfer','conical_chamfer')]
            if finishing:
                content.append('<details><summary>本轮圆角 / 倒角尺寸与分组</summary><table class="finishing-table"><tr><th>定位 / 编号</th><th>结构 / Situs面</th><th>几何计算尺寸</th><th>Situs支撑面（不归属）</th><th>独立人工参考</th></tr>')
                known={r['candidate_id'] for r in model.get('finishing_comparison',[]) if r['all_checks_match']}
                situs=viewer_data[-1]['face_situs']
                for ci,p in finishing:
                    g=p['geometry']
                    if p['class'].endswith('fillet'):
                        dims=f'R{g["radius_mm"]:.6g}；圆弧 {g["angular_sweep_deg"]:.6g}°；轴向范围 {g["axial_span_mm"]:.6g} mm'
                    elif p['class']=='planar_chamfer':
                        dims=f'两侧退让 {g["setback_a_mm"]:.6g} / {g["setback_b_mm"]:.6g} mm；与支撑面夹角 {g["angle_to_support_a_deg"]:.6g}° / {g["angle_to_support_b_deg"]:.6g}°'
                        if g['c_size_mm'] is not None:dims+=f'；C{g["c_size_mm"]:.6g}'
                    else:
                        dims=f'轴向 / 径向退让 {g["axial_setback_mm"]:.6g} / {g["radial_setback_mm"]:.6g} mm；半角 {g["chamfer_angle_deg"]:.6g}°；圆锥顶角 {g["cone_included_angle_deg"]:.6g}°'
                        if g['c_size_mm'] is not None:dims+=f'；C{g["c_size_mm"]:.6g}'
                    content.append(f'<tr><td><button class="group-pick" data-viewer="{model_index}" data-group="{len(model["comparison"])+ci}">定位</button> {esc(p["id"])}</td><td>{esc(TYPE_ZH[p["class"]])}<br>{esc(p["analysis_situs_face_ids"])}</td><td>{esc(dims)}<br>公差：未提供</td><td>{esc([situs.get(i) for i in p["context_face_ids"]])}</td><td>{"与已有人工参考一致" if p["id"] in known else "无完整独立标注；规则通过，建议抽检"}</td></tr>')
                content.append('</table></details>')
            if summary.get('edge_finishing_enabled'):
                pending=[(i,f) for i,f in enumerate(prediction['features']) if f['status']=='needs_review']
                content.append(f'<details open><summary>剩余待复核项：{len(pending)}组</summary><table class="pending-table"><tr><th>定位 / 编号</th><th>建议类别 / Situs面</th><th>保留复核原因</th></tr>')
                failures=(prediction['constraints'].get('edge_finishing_discovery') or {}).get('rejection_reasons_by_geometry_face_group',{})
                for ci,p in pending:
                    reasons=[REASON_ZH.get(r,r) for r in p.get('issues',[])]
                    reasons+=[FINISH_REASON_ZH.get(reason,reason) for ids,reason in failures.items() if set(map(int,ids.split(',')))&set(p['geometry_face_ids'])]
                    content.append(f'<tr><td><button class="group-pick" data-viewer="{model_index}" data-group="{len(model["comparison"])+ci}">定位</button> {esc(p["id"])}</td><td>{esc(p["class"])}<br>{esc(p["analysis_situs_face_ids"])}</td><td>{esc("；".join(dict.fromkeys(reasons)))}</td></tr>')
                content.append('</table></details>')
            content.append('<details><summary>查看全部当前候选及复核原因（含未标注区域）</summary><table><tr><th>定位</th><th>候选</th><th>Situs 面号</th><th>状态</th><th>原因</th></tr>')
            for candidate_index,p in enumerate(prediction['features']):
                reasons='；'.join(REASON_ZH.get(r,r) for r in p.get('issues',[])) or '同轴、连通、朝向、边界及该结构对应的几何检查通过'
                group_index=len(model['comparison'])+candidate_index
                content.append(f'<tr><td><button class="group-pick" data-viewer="{model_index}" data-group="{group_index}">定位面组</button></td><td>{esc(p["id"])} {esc(p["class"])}</td><td>{esc(p["analysis_situs_face_ids"])}</td><td>{esc(STATUS_ZH.get(p.get("status"),p.get("status")))}</td><td>{esc(reasons)}</td></tr>')
            content.append('</table></details>')
        content.append('</details>')
    # 将 JSON 内嵌至 <script type="application/json">，转义 '<' 防止出现 '</script>' 破坏文档结构
    content.append('<script type="application/json" id="viewer-data">'+json.dumps(viewer_data,ensure_ascii=False).replace('<','\\u003c')+'</script>')
    content.append('<script type="application/json" id="review-labels">'+json.dumps(TYPE_ZH, ensure_ascii=False)+'</script>')
    content.append('</main><script>'+js+'</script></body></html>')
    path.write_text('\n'.join(content),encoding='utf-8')


def main():
    """命令行入口：批量对 10 件参考模型执行隔离推理、比对指标、完整性核验并生成报告。"""
    for stream in (sys.stdout,sys.stderr):
        stream.reconfigure(encoding='utf-8',errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'work/runs/aagnet-mfinstseg/current')
    parser.add_argument('--python',type=Path,default=ROOT/'work/aagnet-env/envs/mfinstseg/Scripts/python.exe')
    parser.add_argument('--reuse-predictions',action='store_true')
    args = parser.parse_args(); output = args.output.resolve()
    if not output.is_relative_to(ROOT/'work'):
        parser.error('Experiment output must stay inside work/')
    worksheet = ROOT/'data/output/batch/人工核对清单.md'
    names = re.findall(r'^## \d+\. (.+\.(?:STEP|step))\s*$',worksheet.read_text(encoding='utf-8-sig'),re.M)
    if len(names)!=10 or len(set(names))!=10:
        raise ValueError('Expected the original ten-model selection')
    production = list((ROOT/'data/output/batch').rglob('*.json'))+list((ROOT/'data/reviews').rglob('*.json'))
    production += [ROOT/'data/raw/2026/7-1'/n for n in names]
    before = {str(p):sha(p) for p in production}
    summary = {'schema':'cdcy.aagnet-evaluation.v1','models':[],
               'reference_scope':'Partial references only; face grouping and broad class; not dimensions, tolerances or whole-part precision.',
               'class_mapping':CLASS_MAP}
    output.mkdir(parents=True,exist_ok=True)
    try:
        for i,name in enumerate(names,1):
            source = ROOT/'data/raw/2026/7-1'/name
            destination = output/'models'/(name+'.aagnet.json')
            item = {'source_filename':name,'output_filename':destination.name}
            t = time.monotonic()
            try:
                if not args.reuse_predictions or not destination.is_file():
                    result = subprocess.run([str(args.python),'code/aagnet/infer.py',str(source),'--output',str(destination)],
                        cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',timeout=180,
                        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                    if result.returncode:
                        raise RuntimeError(result.stdout[-5000:])
                prediction = read(destination)
                for key,relative in (('weights_sha256','weights/weight_on_MFInstseg.pth'),
                                     ('attribute_schema_sha256','feature_lists/all.json'),
                                     ('statistics_sha256','weights/attr_stat.json')):
                    if prediction['engine'][key]!=sha(ROOT/'tools/aagnet'/relative):
                        raise ValueError('Cached prediction checkpoint or preprocessing configuration changed')
                rows = compare(read(ROOT/'data/output/batch/models'/(name+'.json')),prediction,source)
                write(destination,prediction)
                item.update(state='success',comparison=rows,mapped_faces=prediction['face_mapping']['mapped_faces'],
                            predicted_instances=len(prediction['features']),engine=prediction['engine'],timings=prediction['timings'])
                print(f'[{i}/10] OK {name}: {len(prediction["features"])} predicted instances',flush=True)
            except Exception as error:
                item.update(state='failed',error=str(error))
                print(f'[{i}/10] FAIL {name}: {str(error)[-350:]}',flush=True)
            item['elapsed_seconds'] = time.monotonic()-t
            summary['models'].append(item)
    finally:
        summary['production_integrity'] = 'unchanged' if all(p.is_file() and sha(p)==before[str(p)] for p in production) else 'CHANGED'
        rows = [r for m in summary['models'] for r in m.get('comparison',[])]
        summary['human_reference_metrics'] = metrics([r for r in rows if r['reference_status']=='human_confirmed'])
        summary['automatic_reference_metrics'] = metrics([r for r in rows if r['reference_status']=='validated_simple_geometry'])
        summary['successful_models'] = sum(m['state']=='success' for m in summary['models'])
        summary['protected_file_hashes'] = before
        write(output/'summary.json',summary)
        report(summary,output/'report.html')
    print(json.dumps({k:summary[k] for k in ('successful_models','human_reference_metrics','automatic_reference_metrics','production_integrity')},ensure_ascii=False))
    return 0 if summary['successful_models']==10 and summary['production_integrity']=='unchanged' else 1


if __name__=='__main__':
    sys.exit(main())
