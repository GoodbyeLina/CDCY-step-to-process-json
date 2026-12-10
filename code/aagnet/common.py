"""Reusable file integrity and face-mapping helpers; standard library only."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path,data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def unique_mapping(predicted,reference):
    """Reciprocal unique geometry match; never infer identity from face order."""
    candidates={}
    for i,s in predicted.items():
        options=[]
        for j,(kind,values) in reference.items():
            if kind!=s['kind'] or values is None or len(values)!=len(s['values']):
                continue
            if all(math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-5) for a,b in zip(values,s['values'])):
                options.append(j)
        candidates[i]=options
    counts=Counter(j for row in candidates.values() for j in row)
    result={i:row[0] for i,row in candidates.items() if len(row)==1 and counts[row[0]]==1}
    if len(result)!=len(predicted) or len(set(result.values()))!=len(reference):
        raise ValueError(f'Ambiguous/incomplete face mapping: {len(result)}/{len(predicted)}, reference {len(reference)}')
    return result
