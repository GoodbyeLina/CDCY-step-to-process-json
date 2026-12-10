"""Isolated official MFInstSeg checkpoint inference; never edits production JSON."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ['chamfer','through_hole','triangular_passage','rectangular_passage','6sides_passage',
           'triangular_through_slot','rectangular_through_slot','circular_through_slot',
           'rectangular_through_step','2sides_through_step','slanted_through_step','Oring','blind_hole',
           'triangular_pocket','rectangular_pocket','6sides_pocket','circular_end_pocket',
           'rectangular_blind_slot','v_circular_end_blind_slot','h_circular_end_blind_slot',
           'triangular_blind_step','circular_blind_step','rectangular_blind_step','round','stock']
DLL_HANDLES = []


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bootstrap(repo):
    cache = ROOT/'work/aagnet-env'
    os.environ.setdefault('DGLBACKEND','pytorch')
    os.environ.setdefault('DGLDEFAULTDIR',str(cache/'dgl'))
    for directory in (cache/'envs/aagnet/Library/bin',cache/'pkgs/occt-7.5.1-h60997fb_2/Library/bin'):
        if directory.is_dir():
            DLL_HANDLES.append(os.add_dll_directory(str(directory)))
    for directory in (cache/'pkgs/pythonocc-core-7.5.1-py310h3dfd51f_1/Lib/site-packages',
                      cache/'occwl-main/src', repo):
        sys.path.insert(0,str(directory))


def canonical(point,direction):
    d = list(direction)
    if next(v for v in d if abs(v)>1e-10)<0:
        d = [-v for v in d]
    t = sum(a*b for a,b in zip(point,d))
    return [point[j]-t*d[j] for j in range(3)],d


def signature(face):
    """Same analytic signature as step_features.signature, using PythonOCC 7.5."""
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
    from OCC.Core.BRepBndLib import brepbndlib
    from OCC.Core.Bnd import Bnd_Box
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.GProp import GProp_GProps
    from OCC.Core.TopAbs import TopAbs_EDGE,TopAbs_VERTEX,TopAbs_FORWARD,TopAbs_REVERSED
    from OCC.Core.TopExp import topexp
    from OCC.Core.TopTools import TopTools_IndexedMapOfShape
    from OCC.Core.TopoDS import topods
    s = BRepAdaptor_Surface(face)
    kind = ['Plane','Cylinder','Cone','Sphere','Torus','BezierSurface','BSplineSurface',
            'SurfaceOfRevolution','SurfaceOfExtrusion','OffsetSurface','OtherSurface'][int(s.GetType())]
    orientation = {int(TopAbs_FORWARD):'TopAbs_FORWARD',int(TopAbs_REVERSED):'TopAbs_REVERSED'}.get(int(face.Orientation()),str(face.Orientation()))
    props = GProp_GProps(); brepgprop.SurfaceProperties(face,props)
    centroid = list(props.CentreOfMass().Coord())
    box = Bnd_Box(); brepbndlib.AddOptimal(face,box,False,False)
    values = [props.Mass(),*centroid,*box.Get()]
    for enum in (TopAbs_EDGE,TopAbs_VERTEX):
        children = TopTools_IndexedMapOfShape(); topexp.MapShapes(face,enum,children)
        measures = []
        for i in range(1,children.Size()+1):
            child = children.FindKey(i)
            if enum==TopAbs_EDGE:
                prop = GProp_GProps(); brepgprop.LinearProperties(child,prop)
                measures.append([prop.Mass(),*prop.CentreOfMass().Coord()])
            else:
                measures.append(list(BRep_Tool.Pnt(topods.Vertex(child)).Coord()))
        values.append(children.Size())
        for measure in sorted(measures,key=lambda row:tuple(round(v,6) for v in row)):
            values.extend(measure)
    if kind=='Cylinder':
        c = s.Cylinder(); p,d = canonical(c.Location().Coord(),c.Axis().Direction().Coord())
        values.extend([c.Radius(),*p,*d])
    return {'kind':kind+':'+orientation,'values':values,'area_mm2':props.Mass(),'centroid_mm':centroid}


def proposals_from_logits(semantic,affinity,bottom,threshold=0.5):
    """Author feature-level benchmark greedy decoder, without GUI centroid split."""
    import numpy as np
    used = np.zeros(len(semantic),dtype=bool)
    groups = []
    for i,row in enumerate(affinity>threshold):
        if used[i] or not row.any():
            continue
        ids = [int(j) for j in np.flatnonzero(row) if not used[j]]
        if not ids:
            continue
        used[ids] = True
        cls = int(semantic[ids].sum(axis=0).argmax())
        if cls==24:
            continue
        groups.append({'id':f'P{len(groups)+1:04d}','class':CLASSES[cls],
                       'aagnet_face_indices':ids,
                       'bottom_face_indices':[j for j in ids if bottom[j]>0.5]})
    return groups


def infer(source,repo,device):
    bootstrap(repo)
    import numpy as np
    import torch
    import dgl
    import timm
    from dataset.AAGExtractor import AAGExtractor
    from models.inst_segmentors import AAGNetSegmentor
    from utils.data_utils import load_one_graph,load_statistics,standardization
    from occwl.solid import Solid
    from occwl.graph import face_adjacency
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    torch.manual_seed(0); np.random.seed(0)
    weights = repo/'weights/weight_on_MFInstseg.pth'
    schema = repo/'feature_lists/all.json'
    stat_path = repo/'weights/attr_stat.json'
    model = AAGNetSegmentor(arch='AAGNetGraphEncoder',num_classes=25,edge_attr_dim=12,node_attr_dim=10,
        edge_attr_emb=64,node_attr_emb=64,edge_grid_dim=0,node_grid_dim=7,edge_grid_emb=0,node_grid_emb=64,
        num_layers=3,delta=2,mlp_ratio=2,drop=0.,drop_path=0.,head_hidden_dim=64,conv_on_edge=False)
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
    model.to(device).eval()
    timings = {}; start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='cdcy-aagnet-') as temp:
        local = Path(temp)/'input.step'; shutil.copyfile(source,local)
        ext = AAGExtractor(local,json.loads(schema.read_text()))
        raw = ext.load_body_from_step(); raw_graph = face_adjacency(Solid(raw))
        descriptors = {i:signature(raw_graph.nodes[i]['face'].topods_shape()) for i in raw_graph.nodes}
        raw_box = Solid(raw).exact_box(); center = raw_box.center(); scale = 2/raw_box.max_box_length()
        # Use this exact imported solid for extraction rather than importing it twice.
        ext.load_body_from_step = lambda: raw
        aag = ext.process()
        scaled_graph = face_adjacency(Solid(ext.body))
        assert list(raw_graph.nodes)==list(scaled_graph.nodes)==list(range(aag['graph']['num_nodes']))
        assert set(raw_graph.edges)==set(scaled_graph.edges)
        # Check graph indices survive upstream normalization by geometry, not by assumption.
        for i in raw_graph.nodes:
            scaled = signature(scaled_graph.nodes[i]['face'].topods_shape()); original = descriptors[i]
            assert original['kind']==scaled['kind']
            assert np.allclose((np.array(original['centroid_mm'])-center)*scale,scaled['centroid_mm'],atol=1e-6)
            assert math.isclose(original['area_mm2']*scale*scale,scaled['area_mm2'],rel_tol=1e-6,abs_tol=1e-7)
        timings['extraction_seconds'] = time.monotonic()-start
        sample = standardization(load_one_graph(source.name,aag),load_statistics(str(stat_path)))
        graph = sample['graph'].to(device)
        if not torch.isfinite(graph.ndata['x']).all() or not torch.isfinite(graph.ndata['grid']).all() or not torch.isfinite(graph.edata['x']).all():
            raise ValueError('Non-finite graph input')
        t = time.monotonic()
        with torch.inference_mode():
            seg,inst,bottom = model(graph)
        for tensor in (seg,inst,bottom):
            if not torch.isfinite(tensor).all():
                raise ValueError('Non-finite network output')
        semantic = seg.cpu().numpy(); probabilities = seg.softmax(-1).cpu().numpy()
        affinity = inst[0].sigmoid().cpu().numpy(); bottom = bottom.sigmoid().cpu().numpy().reshape(-1)
        timings['inference_seconds'] = time.monotonic()-t
        features = proposals_from_logits(semantic,affinity,bottom)
        faces = []
        for i in range(len(semantic)):
            order = probabilities[i].argsort()[::-1][:3]
            faces.append({'aagnet_face_index':i,'signature':descriptors[i],
                          'predicted_class':CLASSES[int(order[0])],
                          'top3':[{'class':CLASSES[int(k)],'score':float(probabilities[i,k])} for k in order],
                          'bottom_score':float(bottom[i])})
    timings['total_seconds_excluding_import_and_model_load'] = time.monotonic()-start
    return {'schema':'cdcy.aagnet-experiment.v1','source_filename':source.name,'source_sha256':sha(source),
            'engine':{'repo_commit':subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),
                      'weights_sha256':sha(weights),'attribute_schema_sha256':sha(schema),'statistics_sha256':sha(stat_path),
                      'weights_name':weights.name,'device':device,'torch':torch.__version__,'dgl':dgl.__version__,
                      'timm':timm.__version__,'numpy':np.__version__,'python':sys.version,
                      'pythonocc':'7.5.1','occt':'7.5.1','occwl':'3.0.0',
                      'normalization':'upstream unit-box scaling plus checkpoint attr_stat standardization',
                      'postprocessing':'author feature-level benchmark greedy decoder; no GUI centroid split',
                      'instance_threshold':0.5,'bottom_threshold':0.5},
            'classes':CLASSES,'faces':faces,'features':features,'graph_edges':aag['graph']['edges'],
            'timings':timings,'status':'experimental_prediction_not_geometry_validated'}


def main():
    for stream in (sys.stdout,sys.stderr):
        stream.reconfigure(encoding='utf-8',errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--repo',type=Path,default=ROOT/'tools/aagnet')
    parser.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(ROOT/'work'):
        parser.error('Experiment output must stay inside work/')
    result = infer(args.input.resolve(),args.repo.resolve(),args.device)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(f'OK: {args.input.name}: {len(result["faces"])} faces, {len(result["features"])} predicted instances')


if __name__=='__main__':
    main()
