"""Compare frozen AAGNet baseline to geometry constraints without touching originals."""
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
from aagnet.evaluate import read,write,sha,compare,metrics,report,CLASS_MAP
from aagnet.refine import constrain,HOLE_CLASSES
from aagnet.compound import COMPOUND_TYPES


def compound_comparison(production,prediction):
    """Score only after discovery, keeping structure and legacy label scores apart."""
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
    return {kind:{'known_features':sum(r['reference_type']==kind for r in rows),
                  'exact_structure_and_group_matches':sum(r['reference_type']==kind and r['exact_structure_and_group_match'] for r in rows),
                  'all_checks_matches':sum(r['reference_type']==kind and r['all_checks_match'] for r in rows)}
            for kind in sorted(COMPOUND_TYPES)}


def score_rows(rows,status):
    return metrics([r for r in rows if r['reference_status']==status])


def main():
    for stream in (sys.stdout,sys.stderr):
        stream.reconfigure(encoding='utf-8',errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=ROOT/'work/runs/aagnet-mfinstseg/current')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--compound-holes',action='store_true',help='Discover and validate stepped and conical-bottom holes')
    args = parser.parse_args(); baseline = args.baseline.resolve()
    previous=ROOT/'work/runs/aagnet-geometry-constraints/current'
    output=(args.output or (ROOT/'work/runs/aagnet-compound-holes/current' if args.compound_holes else previous)).resolve()
    frozen_dirs=[baseline]+([previous] if args.compound_holes else [])
    if not output.is_relative_to(ROOT/'work') or any(output.is_relative_to(p) or p.is_relative_to(output) for p in frozen_dirs):
        parser.error('Output must be in work/ and separate from all frozen experiment inputs')
    worksheet = ROOT/'data/output/batch/人工核对清单.md'
    names = re.findall(r'^## \d+\. (.+\.(?:STEP|step))\s*$',worksheet.read_text(encoding='utf-8-sig'),re.M)
    if len(names)!=10 or len(set(names))!=10:
        raise ValueError('Expected the original ten-model selection')
    protected = list((ROOT/'data/output/batch').rglob('*.json'))+list((ROOT/'data/reviews').rglob('*.json'))
    protected += [ROOT/'data/raw/2026/7-1'/n for n in names]
    before = {str(p):sha(p) for p in protected}
    frozen = {str(p):sha(p) for p in baseline.rglob('*') if p.is_file()}
    prior_hashes={str(p):sha(p) for p in previous.rglob('*') if p.is_file()} if args.compound_holes else {}
    summary = {'schema':'cdcy.aagnet-constrained-evaluation.v1','models':[],
        'title':'AAGNet：沉孔、开口沉孔与钻尖盲孔自动组合对比' if args.compound_holes else 'AAGNet：同轴、连通、内外朝向约束前后对比',
        'compound_holes_enabled':args.compound_holes,
        'class_mapping':CLASS_MAP,'baseline_directory':str(baseline),
        'experiment_scope':'Frozen network outputs, new geometry postprocessing; no retraining or production writes.',
        'reference_scope':'Partial known-feature agreement only. Development set, not an independent generalization benchmark.',
        'known_external_surface_safety':{'known_faces':0,'before_hole_labels':0,'after_hole_labels':0}}
    if args.compound_holes:
        summary['previous_constraint_status_counts']=read(previous/'summary.json')['constraint_status_counts']
    output.mkdir(parents=True,exist_ok=True)
    try:
        for k,name in enumerate(names,1):
            item = {'source_filename':name,'output_filename':name+('.compound.json' if args.compound_holes else '.constrained.json'),
                    'baseline_file':str(baseline/'models'/(name+'.aagnet.json'))}
            try:
                source = ROOT/'data/raw/2026/7-1'/name
                raw = read(item['baseline_file'])
                if sha(source)!=raw['source_sha256']:
                    raise ValueError('Frozen prediction belongs to changed source')
                # This stage receives a fresh geometry-only extraction. Production
                # manufacturing features and confirmations enter only AFTER it ends.
                geometry = extract(source,auto_review=False)
                if 'manufacturing' in geometry:
                    raise ValueError('Geometry constraint input unexpectedly contains reference features')
                with tempfile.TemporaryDirectory(prefix='cdcy-constraints-') as temp:
                    local = Path(temp)/'input.step'; shutil.copyfile(source,local)
                    _,shape = read_pmi(local,with_shape=True)
                    constrained = constrain(geometry,shape,raw,compound_holes=args.compound_holes)
                constrained['baseline_output_sha256'] = sha(item['baseline_file'])
                constrained['constraints']['implementation_sha256'] = sha(ROOT/'code/aagnet/refine.py')
                constrained['constraints']['geometry_validators_sha256']=sha(ROOT/'code/step_features.py')
                if args.compound_holes:
                    constrained['constraints']['compound_implementation_sha256']=sha(ROOT/'code/aagnet/compound.py')
                production = read(ROOT/'data/output/batch/models'/(name+'.json'))
                original_rows = compare(production,copy.deepcopy(raw),source)
                rows = compare(production,constrained,source)
                if args.compound_holes:
                    prior_file=previous/'models'/(name+'.constrained.json')
                    prior=read(prior_file)
                    item.update(previous_file=str(prior_file),previous_comparison=compare(production,prior,source),
                        compound_comparison=compound_comparison(production,constrained))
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
        summary['previous_metrics'] = {} if args.compound_holes else None
        for key,status in [('human_reference_metrics','human_confirmed'),('automatic_reference_metrics','validated_simple_geometry')]:
            summary[key] = score_rows(rows,status)
            summary['baseline_metrics'][key] = score_rows(original_rows,status)
            if args.compound_holes:
                summary['previous_metrics'][key]=score_rows([r for m in summary['models'] for r in m.get('previous_comparison',[])],status)
        if args.compound_holes:
            summary['compound_reference_metrics']=compound_metrics([r for m in summary['models'] for r in m.get('compound_comparison',[])])
            summary['compound_prediction_counts']=dict(Counter(f['class'] for m in summary['models'] if m['state']=='success'
                for f in read(output/'models'/m['output_filename'])['features'] if f['class'] in COMPOUND_TYPES))
            summary['compound_dimension_scope']='Agreement with existing geometry-computed dimensions, not independent metrology or design tolerances.'
        summary['protected_file_hashes'] = before
        summary['frozen_baseline_hashes'] = frozen
        summary['frozen_previous_hashes']=prior_hashes
        write(output/'summary.json',summary)
        report(summary,output/'report.html')
    print(json.dumps({k:summary[k] for k in ('successful_models','human_reference_metrics','automatic_reference_metrics',
        'known_external_surface_safety','production_integrity','baseline_integrity')},ensure_ascii=False))
    if args.compound_holes:
        print(json.dumps(summary['compound_reference_metrics'],ensure_ascii=False))
    return 0 if summary['successful_models']==10 and summary['production_integrity']==summary['baseline_integrity']==summary['previous_integrity']=='unchanged' else 1


if __name__=='__main__':
    sys.exit(main())
