"""在不修改任何原始预测与生产文件的前提下，对比冻结 AAGNet 基线与各阶段几何约束规则。

模块职责：
    1. 支持单件模式（`--outer-profiles` + `--step` + `--prediction`）：对单个零件应用扩展规则与平板外轮廓规则；
    2. 支持 10 件开发集批量对照模式：按开关逐步叠加“基础孔几何约束 -> 复合孔 -> 圆角/倒角 -> 槽腔与复杂孔”，
       并校验上一轮已验证面组是否保持不变或合法重组、待复核面是否未在未经验证时静默消失；
    3. 计算复核队列净减少量、外圆误标安全性指标与复合/倒角尺寸一致性，生成对照 `summary.json` 与 `report.html`。

输入：
    - `--baseline`：冻结的原始 AAGNet 预测目录（默认 `work/runs/aagnet-mfinstseg/current`）。
    - 规则开关：`--compound-holes`、`--edge-finishing`、`--extended-features`、`--outer-profiles`。
    - 生产参考与原始 STEP（仅在几何识别完成后读取用于打分，绝不回写）。

输出：
    - `<output>/models/*.{constrained|compound|finishing|extended|profile}.json`：本轮约束结果。
    - `<output>/summary.json` 与 `<output>/report.html`：多阶段对照指标与离线三维复核报告。
"""
import argparse
import copy
from collections import Counter
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code'))
from extract_step import extract,read_pmi
from aagnet.common import read,write,sha
from aagnet.evaluate import compare,metrics,report,CLASS_MAP
from aagnet.refine import constrain,HOLE_CLASSES
from aagnet.compound import COMPOUND_TYPES
from aagnet.edge_finishing import FINISH_TYPES


def finishing_comparison(production,prediction):
    """将圆角/倒角几何规则输出与人工确认参考特征逐项比对（含面组、类型与关键尺寸）。

    参数：
        production (dict): 生产批次参考 JSON。
        prediction (dict): 本轮几何约束后的预测结果。

    返回：
        list[dict]: 逐条人工确认圆角/倒角参考的比对明细，含尺寸公差核验与总通过标志。
    """
    rows=[]
    for ref in production['manufacturing']['features']:
        kind=ref['type']
        if ref['status']!='human_confirmed' or kind not in FINISH_TYPES:continue
        matches=[f for f in prediction['features'] if f['class']==kind and set(f['geometry_face_ids'])==set(ref['face_ids'])]
        match=matches[0] if len(matches)==1 else None
        keys=(['radius_mm','axial_span_mm'] if kind.endswith('fillet') else
              ['setback_a_mm','setback_b_mm','angle_to_support_a_deg','angle_to_support_b_deg','c_size_mm'] if kind=='planar_chamfer' else
              ['axial_setback_mm','radial_setback_mm','chamfer_angle_deg','cone_included_angle_deg','c_size_mm'])
        dimensions={k:{'reference':ref['geometry'][k],'computed':match['geometry'].get(k) if match else None}
                    for k in keys if k in ref['geometry']}
        dims_ok=bool(match) and bool(dimensions) and all(
            (v['reference'] is None and v['computed'] is None) or
            (isinstance(v['reference'],(int,float)) and isinstance(v['computed'],(int,float)) and
             math.isclose(v['reference'],v['computed'],rel_tol=1e-7,abs_tol=1e-5)) for v in dimensions.values())
        checked=bool(match) and match['status']=='geometry_checks_passed'
        rows.append({'reference_id':ref['id'],'reference_type':kind,'geometry_face_ids':ref['face_ids'],
            'candidate_id':match['id'] if match else None,'exact_structure_and_group_match':bool(match),
            'geometry_checked_match':checked,'dimensions':dimensions,'dimensions_match':dims_ok,
            'all_checks_match':checked and dims_ok})
    return rows


def review_reduction(previous,current):
    """统计上一轮到本轮人工复核队列的组数与唯一面数变化，防止仅靠合并/拆分组虚报减少量。

    参数：
        previous (dict): 上一轮约束结果 JSON。
        current (dict): 本轮约束结果 JSON。

    返回：
        dict: 包含待复核组数变化、唯一面数变化、旧待复核组全量/部分通过统计，以及
        `previous_review_faces_absent_without_passing`（用于断言没有任何待复核面未经验证就消失）。
    """
    before=[f for f in previous['features'] if f['status']=='needs_review']
    after=[f for f in current['features'] if f['status']=='needs_review']
    passed={i for f in current['features'] if f['status']=='geometry_checks_passed' for i in f['geometry_face_ids']}
    prior_faces={i for f in before for i in f['geometry_face_ids']};current_faces={i for f in after for i in f['geometry_face_ids']}
    fully=sum(set(f['geometry_face_ids']).issubset(passed) for f in before)
    partial=sum(bool(set(f['geometry_face_ids'])&passed) and not set(f['geometry_face_ids']).issubset(passed) for f in before)
    newly_verified={i for f in current['features'] if f.get('structure_type') in FINISH_TYPES for i in f['geometry_face_ids']}
    previous_passed={i for f in previous['features'] if f['status']=='geometry_checks_passed' for i in f['geometry_face_ids']}
    return {'before_groups':len(before),'after_groups':len(after),'net_group_reduction':len(before)-len(after),
        'before_review_required_groups':sum(f.get('review_required',f['status']!='geometry_checks_passed') for f in previous['features']),
        'after_review_required_groups':sum(f.get('review_required',f['status']!='geometry_checks_passed') for f in current['features']),
        'before_rejected_hole_groups':sum(f['status']=='hole_label_rejected' for f in previous['features']),
        'after_rejected_hole_groups':sum(f['status']=='hole_label_rejected' for f in current['features']),
        'previous_groups_fully_geometry_checked':fully,'previous_groups_partly_geometry_checked':partial,
        'previous_groups_without_new_passed_faces':len(before)-fully-partial,
        'before_unique_faces':len(prior_faces),'after_unique_faces':len(current_faces),
        'previous_review_faces_now_geometry_checked':len(prior_faces&passed),
        'previous_review_faces_absent_without_passing':sorted(prior_faces-current_faces-passed),
        'newly_recognized_finishing_faces_outside_previous_review':len(newly_verified-prior_faces-previous_passed)}


def compound_comparison(production,prediction):
    """在几何识别完成后，按完整复合孔结构类型（沉孔、开口沉孔、钻尖盲孔）与人工参考逐项打分。

    参数：
        production (dict): 生产批次参考 JSON。
        prediction (dict): 本轮几何约束后的预测结果。

    返回：
        list[dict]: 逐条人工确认复合孔的比对明细，分别核验面组、关键尺寸、关联台阶上下文面及组件角色。
    """
    rows=[]
    for ref in production['manufacturing']['features']:
        if ref['status']!='human_confirmed' or ref['type'] not in COMPOUND_TYPES:
            continue
        kind=ref['type']; ids=set(ref['face_ids'])
        exact=[p for p in prediction['features'] if p['class']==kind and set(p['geometry_face_ids'])==ids]
        match=exact[0] if len(exact)==1 else None
        keys=(['diameter_mm','cylindrical_depth_mm','drill_point_angle_deg','drill_point_height_mm','total_depth_to_tip_mm']
              if kind=='drill_point_blind_hole' else
              ['pilot_diameter_mm','counterbore_diameter_mm','counterbore_depth_mm','pilot_segment_length_mm','total_depth_mm'])
        dimensions={key:{'reference':ref['geometry'][key],
                         'computed':match['geometry'].get(key) if match else None} for key in keys}
        dims_ok=bool(match) and all(isinstance(v['computed'],(int,float)) and
            math.isclose(v['reference'],v['computed'],rel_tol=1e-7,abs_tol=1e-5) for v in dimensions.values())
        context=ref['geometry'].get('shoulder_context_face_ids',[])
        context_ok=bool(match) and set(context)==set(match.get('context_face_ids',[]))
        roles_ok=bool(match) and {k:set(v) for k,v in ref['component_roles'].items()}=={k:set(v) for k,v in match['component_roles'].items()}
        checked=bool(match) and match.get('status')=='geometry_checks_passed'
        rows.append({'reference_id':ref['id'],'reference_type':kind,'geometry_face_ids':sorted(ids),
            'candidate_id':match['id'] if match else None,'exact_structure_and_group_match':bool(match),
            'geometry_checked_match':checked,'dimensions':dimensions,'dimensions_match':dims_ok,
            'context_face_ids':context,'context_match':context_ok,'component_roles_match':roles_ok,
            'all_checks_match':checked and dims_ok and context_ok and roles_ok})
    return rows


def compound_metrics(rows):
    """按复合孔结构类型聚合已知参考数、结构面组一致数与全项检查通过数。

    参数：
        rows (list[dict]): 所有零件的 `compound_comparison()` 合并结果。

    返回：
        dict: 以复合孔类型为键的汇总指标字典。
    """
    return {kind:{'known_features':sum(r['reference_type']==kind for r in rows),
                  'exact_structure_and_group_matches':sum(r['reference_type']==kind and r['exact_structure_and_group_match'] for r in rows),
                  'all_checks_matches':sum(r['reference_type']==kind and r['all_checks_match'] for r in rows)}
            for kind in sorted(COMPOUND_TYPES)}


def score_rows(rows,status):
    """按参考状态（`human_confirmed` 或 `validated_simple_geometry`）筛选比对行并计算指标。"""
    return metrics([r for r in rows if r['reference_status']==status])


def run_frozen(source, raw, **options):
    """从原始 STEP 重新提取纯几何信息（严禁加载生产特征或人工标签），再施加几何约束规则。

    参数：
        source (Path): 原始 STEP 文件路径。
        raw (dict): 冻结的原始 AAGNet 预测结果。
        **options: 透传给 `aagnet.refine.constrain()` 的规则开关（如 `compound_holes`、`edge_finishing` 等）。

    返回：
        dict: 经过几何约束后处理的新结果字典。
    """
    if sha(source) != raw['source_sha256']:
        raise ValueError('Frozen prediction belongs to changed source')
    # 强制关闭 auto_review，确保约束算法输入中不包含任何参考特征答案，杜绝数据泄漏
    geometry = extract(source, auto_review=False)
    if 'manufacturing' in geometry:
        raise ValueError('Geometry constraint input unexpectedly contains reference features')
    with tempfile.TemporaryDirectory(prefix='cdcy-constraints-') as temp:
        local = Path(temp)/'input.step'
        shutil.copyfile(source, local)
        if sha(local) != geometry['source']['sha256'] or sha(local) != raw['source_sha256']:
            raise ValueError('STEP changed during extraction')
        _, shape = read_pmi(local, with_shape=True)
        return constrain(geometry, shape, raw, **options)


def main():
    """命令行入口：分发单件外轮廓模式或 10 件批量多阶段对照评估，并校验所有只读输入完整性。"""
    for stream in (sys.stdout,sys.stderr):
        stream.reconfigure(encoding='utf-8',errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=ROOT/'work/runs/aagnet-mfinstseg/current')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--compound-holes',action='store_true',help='Discover and validate stepped and conical-bottom holes')
    parser.add_argument('--edge-finishing',action='store_true',help='Enable compound holes plus analytic fillet/chamfer discovery')
    parser.add_argument('--extended-features',action='store_true',help='Enable whole complex bores and straight-wall prismatic cavity rules')
    parser.add_argument('--outer-profiles', action='store_true',
                        help='Single STEP: apply extended rules plus uniform plate outer profiles')
    parser.add_argument('--step', type=Path)
    parser.add_argument('--prediction', type=Path, help='Frozen raw .aagnet.json for --step')
    args = parser.parse_args(); baseline = args.baseline.resolve()
    if args.outer_profiles or args.step or args.prediction:
        if not (args.outer_profiles and args.step and args.prediction):
            parser.error('Provide --outer-profiles, --step and --prediction together')
        directory = (args.output or ROOT/'work/runs/plate-outer-profile/current').resolve()
        dest = (directory/(args.step.stem+'.profile.json')).resolve()
        if not dest.is_relative_to(ROOT/'work') or dest in {args.step.resolve(),args.prediction.resolve()}:
            parser.error('Use a separate output in work/')
        raw = read(args.prediction)
        if raw.get('schema') != 'cdcy.aagnet-experiment.v1':
            parser.error('Expected a raw AAGNet prediction')
        prediction = run_frozen(args.step, raw, outer_profiles=True)
        write(dest, prediction)
        print(dest, dict(Counter(f['status'] for f in prediction['features'])))
        return 0
    args.edge_finishing = args.edge_finishing or args.extended_features
    compound_enabled=args.compound_holes or args.edge_finishing
    geometry_previous=ROOT/'work/runs/aagnet-geometry-constraints/current'
    previous=(ROOT/'work/runs/aagnet-edge-finishing/current' if args.extended_features else
              ROOT/'work/runs/aagnet-compound-holes/current' if args.edge_finishing else geometry_previous)
    task='prismatic-complex-holes' if args.extended_features else 'aagnet-edge-finishing' if args.edge_finishing else 'aagnet-compound-holes' if compound_enabled else 'aagnet-geometry-constraints'
    suffix='.extended.json' if args.extended_features else '.finishing.json' if args.edge_finishing else '.compound.json' if compound_enabled else '.constrained.json'
    output=(args.output or ROOT/'work/runs'/task/'current').resolve()
    frozen_dirs=[baseline]+([geometry_previous] if compound_enabled else [])+([previous] if args.edge_finishing else [])
    if args.extended_features:
        frozen_dirs.append(ROOT/'work/runs/aagnet-compound-holes/current')
    # 严格隔离输出目录：必须位于 work/ 下，且不能与任何冻结的基线/上一轮目录重叠
    if not output.is_relative_to(ROOT/'work') or any(output.is_relative_to(p) or p.is_relative_to(output) for p in frozen_dirs):
        parser.error('Output must be in work/ and separate from all frozen experiment inputs')
    worksheet = ROOT/'data/output/batch/人工核对清单.md'
    names = re.findall(r'^## \d+\. (.+\.(?:STEP|step))\s*$',worksheet.read_text(encoding='utf-8-sig'),re.M)
    if len(names)!=10 or len(set(names))!=10:
        raise ValueError('Expected the original ten-model selection')
    # 记录运行前全部受保护生产文件、冻结基线与上一轮结果的 SHA-256，结束时验证均未被篡改
    protected = list((ROOT/'data/output/batch').rglob('*.json'))+list((ROOT/'data/reviews').rglob('*.json'))
    protected += [ROOT/'data/raw/2026/7-1'/n for n in names]
    before = {str(p):sha(p) for p in protected}
    frozen = {str(p):sha(p) for p in baseline.rglob('*') if p.is_file()}
    prior_hashes={str(p):sha(p) for directory in frozen_dirs[1:] for p in directory.rglob('*') if p.is_file()}
    summary = {'schema':'cdcy.aagnet-constrained-evaluation.v1','models':[],
        'title':'槽腔、台阶与复杂孔几何规则对比' if args.extended_features else 'AAGNet：圆角与倒角自动识别组合对比' if args.edge_finishing else 'AAGNet：沉孔、开口沉孔与钻尖盲孔自动组合对比' if compound_enabled else 'AAGNet：同轴、连通、内外朝向约束前后对比',
        'extended_features_enabled':args.extended_features,
        'compound_holes_enabled':compound_enabled,'edge_finishing_enabled':args.edge_finishing,
        'class_mapping':CLASS_MAP,'baseline_directory':str(baseline),
        'experiment_scope':'Frozen network outputs, new geometry postprocessing; no retraining or production writes.',
        'reference_scope':'Partial known-feature agreement only. Development set, not an independent generalization benchmark.',
        'known_external_surface_safety':{'known_faces':0,'before_hole_labels':0,'after_hole_labels':0}}
    if compound_enabled:
        summary['previous_constraint_status_counts']=read(previous/'summary.json')['constraint_status_counts']
    if args.edge_finishing:
        summary['stage_comparison_title']='原始预测 → 上一轮复合孔组合 → 本轮圆角/倒角'
        summary['previous_stage_label']='上一轮复合孔组合'
    if args.extended_features:
        summary['stage_comparison_title']='原始预测 → 上一轮圆角/倒角 → 本轮槽腔/复杂孔'
        summary['previous_stage_label']='上一轮圆角/倒角规则'
    output.mkdir(parents=True,exist_ok=True)
    try:
        for k,name in enumerate(names,1):
            item = {'source_filename':name,'output_filename':name+suffix,
                    'baseline_file':str(baseline/'models'/(name+'.aagnet.json'))}
            try:
                source = ROOT/'data/raw/2026/7-1'/name
                raw = read(item['baseline_file'])
                constrained = run_frozen(source, raw, compound_holes=compound_enabled,
                                         edge_finishing=args.edge_finishing,
                                         extended_features=args.extended_features)
                constrained['baseline_output_sha256'] = sha(item['baseline_file'])
                constrained['constraints']['implementation_sha256'] = sha(ROOT/'code/aagnet/refine.py')
                constrained['constraints']['geometry_validators_sha256']=sha(ROOT/'code/step_features.py')
                if compound_enabled:
                    constrained['constraints']['compound_implementation_sha256']=sha(ROOT/'code/aagnet/compound.py')
                if args.edge_finishing:
                    constrained['constraints']['edge_finishing_implementation_sha256']=sha(ROOT/'code/aagnet/edge_finishing.py')
                if args.extended_features:
                    constrained['constraints']['extended_implementation_sha256']={name:sha(ROOT/'code/aagnet'/name) for name in ('bores.py','prismatic.py')}
                production = read(ROOT/'data/output/batch/models'/(name+'.json'))
                original_rows = compare(production,copy.deepcopy(raw),source)
                rows = compare(production,constrained,source)
                if compound_enabled:
                    prior_file=previous/'models'/(name+('.finishing.json' if args.extended_features else '.compound.json' if args.edge_finishing else '.constrained.json'))
                    prior=read(prior_file)
                    item.update(previous_file=str(prior_file),previous_comparison=compare(production,prior,source),
                        compound_comparison=compound_comparison(production,constrained))
                    if args.edge_finishing:
                        item.update(finishing_comparison=finishing_comparison(production,constrained),
                            review_reduction=review_reduction(prior,constrained),
                            finishing_prediction_counts=constrained['constraints']['edge_finishing_discovery']['accepted_counts'])
                        # 回归保护：上一轮已通过几何检查的面组必须继续保留；开启扩展规则后允许重组为更大的完整结构，但不能丢失验证
                        prior_passed={tuple(sorted(f['geometry_face_ids'])):f for f in prior['features'] if f['status']=='geometry_checks_passed'}
                        current_passed={tuple(sorted(f['geometry_face_ids'])):f for f in constrained['features'] if f['status']=='geometry_checks_passed'}
                        item['previous_verified_groups_preserved']=all(ids in current_passed and f['class']==current_passed[ids]['class']
                            and all(current_passed[ids]['geometry'].get(k)==v for k,v in f['geometry'].items()) for ids,f in prior_passed.items())
                        if not item['previous_verified_groups_preserved']:
                            if not args.extended_features:raise ValueError('Previously verified geometry changed')
                            item['previous_verified_groups_reassembled']=[{'old_face_ids':list(ids),'old_class':f['class'],
                                'new_features':[{'id':p['id'],'class':p['class']} for p in current_passed.values()
                                                if set(ids).issubset(p['geometry_face_ids'])]}
                                for ids,f in prior_passed.items() if ids not in current_passed]
                            if any(not r['new_features'] for r in item['previous_verified_groups_reassembled']):
                                raise ValueError('Previously verified faces lost validation')
                            for ids,f in prior_passed.items():
                                if ids in current_passed and (f['class']!=current_passed[ids]['class'] or
                                    any(current_passed[ids]['geometry'].get(k)!=v for k,v in f['geometry'].items())):
                                    raise ValueError('Unchanged feature membership changed its type or dimensions')
                        if item['review_reduction']['previous_review_faces_absent_without_passing']:
                            raise ValueError('Review faces disappeared without geometric validation')
                write(output/'models'/item['output_filename'],constrained)
                original_faces = {f['geometry_face_id']:f for f in raw['faces']}
                current_faces = {f['geometry_face_id']:f for f in constrained['faces']}
                known_external = {i for f in production['manufacturing']['features']
                                  if f['type']=='external_cylindrical_flange' and f['status']=='human_confirmed' for i in f['face_ids']}
                safety = summary['known_external_surface_safety']
                safety['known_faces'] += len(known_external)
                safety['before_hole_labels'] += sum(original_faces[i]['predicted_class'] in HOLE_CLASSES for i in known_external)
                safety['after_hole_labels'] += sum(current_faces[i]['predicted_class'] in HOLE_CLASSES for i in known_external)
                item.update(state='success',comparison=rows,baseline_comparison=original_rows,
                    mapped_faces=constrained['face_mapping']['mapped_faces'],predicted_instances=len(constrained['features']),
                    original_predicted_instances=len(raw['features']),
                    constraint_status_counts=dict(Counter(f['status'] for f in constrained['features'])),
                    action_counts=dict(Counter(a['action'] for a in constrained['actions'])))
                print(f'[{k}/10] OK {name}: {len(raw["features"])} -> {len(constrained["features"])} groups',flush=True)
            except Exception as error:
                item.update(state='failed',error=f'{type(error).__name__}: {error}')
                print(f'[{k}/10] FAIL {name}: {item["error"]}',flush=True)
            summary['models'].append(item)
    finally:
        summary['production_integrity'] = 'unchanged' if all(Path(p).is_file() and sha(p)==h for p,h in before.items()) else 'CHANGED'
        summary['baseline_integrity'] = 'unchanged' if all(Path(p).is_file() and sha(p)==h for p,h in frozen.items()) else 'CHANGED'
        summary['previous_integrity']='unchanged' if all(Path(p).is_file() and sha(p)==h for p,h in prior_hashes.items()) else 'CHANGED'
        summary['successful_models'] = sum(m['state']=='success' for m in summary['models'])
        counts=Counter()
        for m in summary['models']:
            counts.update(m.get('constraint_status_counts',{}))
        summary['constraint_status_counts']=dict(counts)
        rows = [r for m in summary['models'] for r in m.get('comparison',[])]
        original_rows = [r for m in summary['models'] for r in m.get('baseline_comparison',[])]
        summary['baseline_metrics'] = {}
        summary['previous_metrics'] = {} if compound_enabled else None
        for key,status in [('human_reference_metrics','human_confirmed'),('automatic_reference_metrics','validated_simple_geometry')]:
            summary[key] = score_rows(rows,status)
            summary['baseline_metrics'][key] = score_rows(original_rows,status)
            if compound_enabled:
                summary['previous_metrics'][key]=score_rows([r for m in summary['models'] for r in m.get('previous_comparison',[])],status)
        if compound_enabled:
            summary['compound_reference_metrics']=compound_metrics([r for m in summary['models'] if m['state']=='success' for r in m.get('compound_comparison',[])])
            summary['compound_prediction_counts']=dict(Counter(f['class'] for m in summary['models'] if m['state']=='success'
                for f in read(output/'models'/m['output_filename'])['features'] if f['class'] in COMPOUND_TYPES))
            summary['compound_dimension_scope']='Agreement with existing geometry-computed dimensions, not independent metrology or design tolerances.'
        if args.edge_finishing:
            finishing_rows=[r for m in summary['models'] if m['state']=='success' for r in m.get('finishing_comparison',[])]
            summary['finishing_reference_metrics']={kind:{'known_features':sum(r['reference_type']==kind for r in finishing_rows),
                'all_checks_matches':sum(r['reference_type']==kind and r['all_checks_match'] for r in finishing_rows)} for kind in sorted(FINISH_TYPES)}
            summary['finishing_prediction_counts']=dict(sum((Counter(m.get('finishing_prediction_counts',{})) for m in summary['models'] if m['state']=='success'),Counter()))
            reductions=[m['review_reduction'] for m in summary['models'] if m['state']=='success']
            summary['review_reduction']={k:sum(r[k] for r in reductions) for k in reductions[0] if k!='previous_review_faces_absent_without_passing'} if reductions else {}
        if args.extended_features:
            from aagnet.bores import BORE_TYPES
            from aagnet.prismatic import PRISMATIC_TYPES
            summary['extended_prediction_counts']=dict(Counter(f['class'] for m in summary['models'] if m['state']=='success'
                for f in read(output/'models'/m['output_filename'])['features']
                if f['status']=='geometry_checks_passed' and f.get('structure_type') in BORE_TYPES|PRISMATIC_TYPES))
            summary['extended_reference_scope']='New classes have no complete independent real-part annotations. Constructed CAD regression is separate from this development-set comparison.'
        summary['protected_file_hashes'] = before
        summary['frozen_baseline_hashes'] = frozen
        summary['frozen_previous_hashes']=prior_hashes
        write(output/'summary.json',summary)
        report(summary,output/'report.html')
    print(json.dumps({k:summary[k] for k in ('successful_models','human_reference_metrics','automatic_reference_metrics',
        'known_external_surface_safety','production_integrity','baseline_integrity')},ensure_ascii=False))
    if compound_enabled:
        print(json.dumps(summary['compound_reference_metrics'],ensure_ascii=False))
    if args.edge_finishing:
        print(json.dumps({'finishing_reference_metrics':summary['finishing_reference_metrics'],
                          'review_reduction':summary['review_reduction']},ensure_ascii=False))
    return 0 if summary['successful_models']==10 and summary['production_integrity']==summary['baseline_integrity']==summary['previous_integrity']=='unchanged' else 1


if __name__=='__main__':
    sys.exit(main())
