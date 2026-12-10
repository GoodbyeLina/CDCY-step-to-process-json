"""Compare frozen AAGNet baseline to geometry constraints without touching originals."""
import argparse
import copy
from collections import Counter
import json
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


def score_rows(rows,status):
    return metrics([r for r in rows if r['reference_status']==status])


def main():
    for stream in (sys.stdout,sys.stderr):
        stream.reconfigure(encoding='utf-8',errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=ROOT/'work/runs/aagnet-mfinstseg/current')
    parser.add_argument('--output',type=Path,default=ROOT/'work/runs/aagnet-geometry-constraints/current')
    args = parser.parse_args(); baseline = args.baseline.resolve(); output = args.output.resolve()
    if not output.is_relative_to(ROOT/'work') or output.is_relative_to(baseline) or baseline.is_relative_to(output):
        parser.error('Constrained output must be in work/ and separate from the frozen baseline')
    worksheet = ROOT/'data/output/batch/人工核对清单.md'
    names = re.findall(r'^## \d+\. (.+\.(?:STEP|step))\s*$',worksheet.read_text(encoding='utf-8-sig'),re.M)
    if len(names)!=10 or len(set(names))!=10:
        raise ValueError('Expected the original ten-model selection')
    protected = list((ROOT/'data/output/batch').rglob('*.json'))+list((ROOT/'data/reviews').rglob('*.json'))
    protected += [ROOT/'data/raw/2026/7-1'/n for n in names]
    before = {str(p):sha(p) for p in protected}
    frozen = {str(p):sha(p) for p in baseline.rglob('*') if p.is_file()}
    summary = {'schema':'cdcy.aagnet-constrained-evaluation.v1','models':[],
        'title':'AAGNet：同轴、连通、内外朝向约束前后对比',
        'class_mapping':CLASS_MAP,'baseline_directory':str(baseline),
        'experiment_scope':'Frozen network outputs, new geometry postprocessing; no retraining or production writes.',
        'reference_scope':'Partial known-feature agreement only. Development set, not an independent generalization benchmark.',
        'known_external_surface_safety':{'known_faces':0,'before_hole_labels':0,'after_hole_labels':0}}
    output.mkdir(parents=True,exist_ok=True)
    try:
        for k,name in enumerate(names,1):
            item = {'source_filename':name,'output_filename':name+'.constrained.json',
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
                    constrained = constrain(geometry,shape,raw)
                constrained['baseline_output_sha256'] = sha(item['baseline_file'])
                constrained['constraints']['implementation_sha256'] = sha(ROOT/'code/aagnet/refine.py')
                production = read(ROOT/'data/output/batch/models'/(name+'.json'))
                original_rows = compare(production,copy.deepcopy(raw),source)
                rows = compare(production,constrained,source)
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
        summary['successful_models'] = sum(m['state']=='success' for m in summary['models'])
        counts=Counter()
        for m in summary['models']:
            counts.update(m.get('constraint_status_counts',{}))
        summary['constraint_status_counts']=dict(counts)
        rows = [r for m in summary['models'] for r in m.get('comparison',[])]
        original_rows = [r for m in summary['models'] for r in m.get('baseline_comparison',[])]
        summary['baseline_metrics'] = {}
        for key,status in [('human_reference_metrics','human_confirmed'),('automatic_reference_metrics','validated_simple_geometry')]:
            summary[key] = score_rows(rows,status)
            summary['baseline_metrics'][key] = score_rows(original_rows,status)
        summary['protected_file_hashes'] = before
        summary['frozen_baseline_hashes'] = frozen
        write(output/'summary.json',summary)
        report(summary,output/'report.html')
    print(json.dumps({k:summary[k] for k in ('successful_models','human_reference_metrics','automatic_reference_metrics',
        'known_external_surface_safety','production_integrity','baseline_integrity')},ensure_ascii=False))
    return 0 if summary['successful_models']==10 and summary['production_integrity']==summary['baseline_integrity']=='unchanged' else 1


if __name__=='__main__':
    sys.exit(main())
