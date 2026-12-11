"""Run the original ten models in isolation and compare only known reference features."""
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
    """Small display mesh only; all numeric evaluation uses the analytic shape."""
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRep import BRep_Tool
    from OCP.TopLoc import TopLoc_Location
    BRepMesh_IncrementalMesh(shape,0.25,False,0.35,True).Perform()
    result = []
    for i in range(1,faces.Extent()+1):
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(TopoDS.Face_s(faces.FindKey(i)),location)
        if triangulation is None:
            continue
        transform = location.Transformation()
        points = []
        for j in range(1,triangulation.NbNodes()+1):
            p = triangulation.Node(j).Transformed(transform)
            points.append([round(p.X(),5),round(p.Y(),5),round(p.Z(),5)])
        triangles = [[v-1 for v in triangulation.Triangle(j).Get()] for j in range(1,triangulation.NbTriangles()+1)]
        result.append({'geometry_face_id':i,'vertices':points,'triangles':triangles})
    return result

# Broad category correspondences, not equivalence of machining processes.
# In particular, circular_through_slot in MFInstSeg is an open semicircular
# profile, not our closed obround through slot: it must not be mapped by name.
CLASS_MAP = {'through_hole':'through_hole','flat_bottom_blind_hole':'blind_hole',
             'drill_point_blind_hole':'blind_hole','internal_fillet':'round',
             'external_fillet':'round','conical_chamfer':'chamfer'}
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
STATUS_ZH = {'geometry_checks_passed':'几何检查通过（试验）','needs_review':'待人工复核',
             'hole_label_rejected':'孔标签已拒绝，外圆用途待复核','raw_neural_prediction':'原始网络建议'}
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
    # The reference was imported by this same maintained XDE extractor.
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


def report(summary,path):
    esc = lambda v:html.escape(str(v))
    manual = summary['human_reference_metrics']; auto = summary['automatic_reference_metrics']
    content = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>AAGNet 十模型试验</title>',
        '<style>body{font:16px/1.65 "Microsoft YaHei",sans-serif;max-width:1300px;margin:32px auto;padding:0 24px;color:#202932;background:#fafafa}table{border-collapse:collapse;width:100%;font-size:14px;margin:12px 0 30px}th,td{border:1px solid #d6dce2;padding:9px;text-align:left;vertical-align:top}th{background:#e8eff6}.ok{color:#137333}.bad{color:#b3261e}.note{background:#fff3d8;padding:16px}summary{cursor:pointer;font-weight:bold}a{color:#145da0}</style>',
        '<h1>'+esc(summary.get('title','AAGNet · MFInstSeg 预训练模型：首轮十零件试验'))+'</h1>',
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
    content.append('<h2>逐零件结果</h2><p>拖动模型旋转，滚轮缩放。下拉框可切换原始/约束后类别或选中某个参考/预测面组。黄色表示所选组；模型着色仅供显示，未修改原 STEP。</p>')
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
            'groups':[{'label':f'参考 {r["reference_id"]} {TYPE_ZH.get(r["reference_type"],r["reference_type"])}',
                       'faces':r['geometry_face_ids']} for r in model['comparison']]+
                     [{'label':f'当前 {p["id"]} {p["class"]} · {STATUS_ZH.get(p.get("status"),p.get("status","原始预测"))}','faces':p['geometry_face_ids']} for p in prediction['features']]+
                     ([{'label':f'原始 AI {p["id"]} {p["class"]}','faces':p['geometry_face_ids']} for p in baseline_prediction['features']] if baseline_prediction else [])+
                     ([{'label':f'上一轮 {p["id"]} {p["class"]}','faces':p['geometry_face_ids']} for p in previous_prediction['features']] if previous_prediction else [])})
        previous_option=f'<option value="previous">{esc(summary.get("previous_stage_label","上一轮几何约束"))}面类别着色</option>' if previous_prediction else ''
        status_option='<option value="status" selected>验证状态：绿色通过 / 橙色待复核 / 紫色孔标签已拒绝 / 灰色未分组</option>' if summary.get('edge_finishing_enabled') else ''
        content.append(f'<select class="groups" data-index="{model_index}">{status_option}<option value="">当前面类别着色</option><option value="raw">原始 AI 面类别着色</option>{previous_option}</select><div style="display:flex;gap:20px;flex-wrap:wrap"><canvas id="view{model_index}" width="760" height="380" style="max-width:100%;background:#e9edf2;border-radius:12px;touch-action:none"></canvas><div id="legend{model_index}" style="font-size:13px"></div></div><p id="pick{model_index}">点击面可查看 Situs 面号、状态和预测类别。几何修正没有神经网络分数，显示为 —。</p>')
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
    content.append('<script type="application/json" id="viewer-data">'+json.dumps(viewer_data,ensure_ascii=False).replace('<','\\u003c')+'</script>')
    content.append(r'''<script>
const palette=['#d28548','#4393c3','#8e63b7','#d45d72','#429d78','#b59135','#5872c1','#c05b9b','#6b9e45','#c27b43','#6e74a7','#ac8a59','#1a9f9a','#a66cbd','#bf6b68','#5a93ab','#d79a35','#a76c3a','#5980bd','#ba5590','#75a24c','#cf7152','#6f8f72','#8a65cb','#b4bec8'];
const classes=['chamfer','through_hole','triangular_passage','rectangular_passage','6sides_passage','triangular_through_slot','rectangular_through_slot','circular_through_slot','rectangular_through_step','2sides_through_step','slanted_through_step','Oring','blind_hole','triangular_pocket','rectangular_pocket','6sides_pocket','circular_end_pocket','rectangular_blind_slot','v_circular_end_blind_slot','h_circular_end_blind_slot','triangular_blind_step','circular_blind_step','rectangular_blind_step','round','stock'];
classes.push('external_cylinder','unresolved_hole_candidate');palette.push('#e68b32','#c64e63');
classes.push('counterbore','open_counterbore','drill_point_blind_hole');palette.push('#1b9d9b','#5965d9','#a050b2');
classes.push('geometry_checks_passed','needs_review','hole_label_rejected','not_grouped');palette.push('#249b79','#e89d26','#b56dd8','#b4bec8');
const statusNames={geometry_checks_passed:'几何检查通过',needs_review:'待复核',hole_label_rejected:'孔标签已拒绝',not_grouped:'未分组',raw_neural_prediction:'原始网络建议'};
const records=JSON.parse(document.querySelector('#viewer-data').textContent);
document.querySelectorAll('.group-pick').forEach(b=>b.addEventListener('click',()=>{let s=document.querySelector('select[data-index="'+b.dataset.viewer+'"]');s.value=b.dataset.group;s.dispatchEvent(new Event('change'));s.scrollIntoView({behavior:'smooth',block:'center'})}));
for(const d of records){
 const c=document.querySelector('#view'+d.index),ctx=c.getContext('2d'),sel=document.querySelector('select[data-index="'+d.index+'"]');
 d.groups.forEach((g,i)=>{let o=document.createElement('option');o.value=i;o.textContent=g.label;sel.appendChild(o)});
 let legendMode=null;
 function legend(active,selected){if(legendMode===sel.value)return;legendMode=sel.value;const box=document.querySelector('#legend'+d.index);box.replaceChildren();const entries=selected?[['所选面组','#f7bf35'],['其他面','#b6c0ca']]:[...new Set(Object.values(active))].map(n=>[statusNames[n]||n,palette[classes.indexOf(n)]||'#b4bec8']);for(const [name,color] of entries){let p=document.createElement('div'),sw=document.createElement('span');sw.style.cssText='display:inline-block;width:14px;height:14px;margin-right:6px;background:'+color;p.appendChild(sw);p.appendChild(document.createTextNode(name));box.appendChild(p)}}
 let pts=d.mesh.flatMap(f=>f.vertices),lo=[0,1,2].map(i=>Math.min(...pts.map(p=>p[i]))),hi=[0,1,2].map(i=>Math.max(...pts.map(p=>p[i]))),center=lo.map((v,i)=>(v+hi[i])/2),extent=Math.max(...hi.map((v,i)=>v-lo[i]));
 let yaw=-.65,pitch=.6,zoom=1,drag=null,moved=false,drawn=[];
 const project=p=>{let x=p[0]-center[0],y=p[1]-center[1],z=p[2]-center[2],xx=x*Math.cos(yaw)-y*Math.sin(yaw),yy=x*Math.sin(yaw)+y*Math.cos(yaw),depth=yy*Math.cos(pitch)+z*Math.sin(pitch),height=z*Math.cos(pitch)-yy*Math.sin(pitch),s=290/extent*zoom;return [c.width/2+xx*s,c.height/2-height*s,depth]};
 function draw(){ctx.clearRect(0,0,c.width,c.height);let triangles=[],selected=['','raw','previous','status'].includes(sel.value)?null:new Set(d.groups[Number(sel.value)].faces),activeClasses=sel.value==='status'?d.face_statuses:sel.value==='raw'?d.raw_face_classes:sel.value==='previous'?d.previous_face_classes:d.face_classes;
 legend(activeClasses,selected);
 for(const f of d.mesh){let v=f.vertices.map(project),color=selected?(selected.has(f.geometry_face_id)?'#f7bf35':'#b6c0ca'):palette[classes.indexOf(activeClasses[f.geometry_face_id])]||'#b4bec8';for(const tri of f.triangles){let p=tri.map(i=>v[i]);triangles.push({p,color,id:f.geometry_face_id,depth:p.reduce((s,v)=>s+v[2],0)/3})}}
 triangles.sort((a,b)=>a.depth-b.depth);drawn=triangles;
 for(const t of triangles){let p=t.p;ctx.beginPath();ctx.moveTo(p[0][0],p[0][1]);ctx.lineTo(p[1][0],p[1][1]);ctx.lineTo(p[2][0],p[2][1]);ctx.closePath();ctx.fillStyle=t.color;ctx.fill();ctx.strokeStyle=t.color;ctx.lineWidth=.45;ctx.stroke()}}
 sel.addEventListener('change',draw);
 c.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];moved=false;c.setPointerCapture(e.pointerId)});
 c.addEventListener('pointermove',e=>{if(!drag)return;let dx=e.clientX-drag[0],dy=e.clientY-drag[1];if(Math.abs(dx)+Math.abs(dy)>1)moved=true;yaw+=dx*.009;pitch=Math.max(-1.5,Math.min(1.5,pitch+dy*.009));drag=[e.clientX,e.clientY];draw()});
 c.addEventListener('pointerup',e=>{drag=null;if(moved)return;let r=c.getBoundingClientRect(),x=(e.clientX-r.left)*c.width/r.width,y=(e.clientY-r.top)*c.height/r.height;let hit=[...drawn].reverse().find(t=>{let signs=t.p.map((p,i)=>{let q=t.p[(i+1)%3];return (x-q[0])*(p[1]-q[1])-(p[0]-q[0])*(y-q[1])});return signs.every(v=>v>=0)||signs.every(v=>v<=0)});if(hit)document.querySelector('#pick'+d.index).textContent='Situs 面 '+d.face_situs[hit.id]+' · 原始 '+d.raw_face_classes[hit.id]+' → 当前 '+d.face_classes[hit.id]+' · '+statusNames[d.face_statuses[hit.id]]});
 c.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.3,Math.min(4,zoom*Math.exp(-e.deltaY*.001)));draw()},{passive:false});
 draw();
}
</script></html>''')
    path.write_text('\n'.join(content),encoding='utf-8')


def main():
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
