"""独立运行官方 AAGNet（MFInstSeg）预训练权重推理，严禁修改任何生产 JSON。

模块职责：
    在隔离的 PythonOCC 7.5 / DGL / PyTorch 环境中加载单个 STEP 模型，提取属性邻接图（AAG），
    运行官方 MFInstSeg 权重执行面级语义分割、实例亲和矩阵与底面预测，并输出带有几何签名
    的试验 JSON，供后续跨引擎面映射与几何约束后处理使用。

输入：
    - 命令行位置参数 `input`：原始 STEP 模型路径。
    - `--repo`：本地 AAGNet 仓库目录（包含权重、特征列表和归一化统计文件）。
    - `--device`：推理设备（`cpu` 或 `cuda`）。

输出：
    - `--output`：写入 `work/` 目录下的试验推理 JSON（包含引擎指纹、逐面几何签名、
      Top-3 类别概率、底面得分、贪心解码实例分组、图边列表与耗时）。
"""
import argparse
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
sys.path.insert(0,str(ROOT/'code'))
from aagnet.common import sha,write
# MFInstSeg 官方 25 类加工特征标签顺序（索引 24 为 stock 毛坯面，不可随意调整顺序）
CLASSES = ['chamfer','through_hole','triangular_passage','rectangular_passage','6sides_passage',
           'triangular_through_slot','rectangular_through_slot','circular_through_slot',
           'rectangular_through_step','2sides_through_step','slanted_through_step','Oring','blind_hole',
           'triangular_pocket','rectangular_pocket','6sides_pocket','circular_end_pocket',
           'rectangular_blind_slot','v_circular_end_blind_slot','h_circular_end_blind_slot',
           'triangular_blind_step','circular_blind_step','rectangular_blind_step','round','stock']
# 保存 os.add_dll_directory 返回的句柄引用，防止被垃圾回收后提前卸载 Windows DLL 搜索路径
DLL_HANDLES = []


def bootstrap(repo):
    """初始化隔离推理所需的环境变量、OCCT 7.5 DLL 搜索路径与 Python 模块路径。

    参数：
        repo (Path): AAGNet 上游代码仓库根目录。
    """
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
    """将三维直线（如圆柱轴线）规范化为唯一表示，消除方向正负号与参考点滑动歧义。

    参数：
        point (Iterable[float]): 轴线上任意一点坐标 (x, y, z)。
        direction (Iterable[float]): 轴线单位方向向量 (dx, dy, dz)。

    返回：
        tuple[list[float], list[float]]: (垂足点坐标, 规范化方向向量)。
        通过强制首个非零分量为正、并将参考点投影到过原点的垂足，保证跨 OCCT 版本比较一致。
    """
    d = list(direction)
    # 约定第一个绝对值大于 1e-10 的方向分量为正，避免反向轴线导致签名不一致
    if next(v for v in d if abs(v)>1e-10)<0:
        d = [-v for v in d]
    # 减去沿轴线方向的投影，得到轴线上距离原点最近的唯一垂足点
    t = sum(a*b for a,b in zip(point,d))
    return [point[j]-t*d[j] for j in range(3)],d


def signature(face):
    """使用 PythonOCC 7.5 计算单张拓扑面的解析几何签名（与 step_features.signature 保持同构）。

    参数：
        face (TopoDS_Face): 待提取签名的 B-Rep 拓扑面。

    返回：
        dict: 包含曲面类型与朝向组合 `kind`、用于跨引擎精确匹配的数值特征向量 `values`、
        面积 `area_mm2` 与质心 `centroid_mm`。
    """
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
    # 记录曲面解析类型与拓扑朝向（FORWARD/REVERSED），用于区分内外法向一致的对称面
    s = BRepAdaptor_Surface(face)
    kind = ['Plane','Cylinder','Cone','Sphere','Torus','BezierSurface','BSplineSurface',
            'SurfaceOfRevolution','SurfaceOfExtrusion','OffsetSurface','OtherSurface'][int(s.GetType())]
    orientation = {int(TopAbs_FORWARD):'TopAbs_FORWARD',int(TopAbs_REVERSED):'TopAbs_REVERSED'}.get(int(face.Orientation()),str(face.Orientation()))
    props = GProp_GProps(); brepgprop.SurfaceProperties(face,props)
    centroid = list(props.CentreOfMass().Coord())
    # 使用精确包围盒（AddOptimal）避免网格近似带来的跨引擎容差抖动
    box = Bnd_Box(); brepbndlib.AddOptimal(face,box,False,False)
    values = [props.Mass(),*centroid,*box.Get()]
    # 按边、顶点汇总子拓扑几何量并排序，消除不同 OCCT 版本遍历顺序差异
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
        # 圆柱面额外附带半径与规范化轴线，防止对称同面积圆柱面发生误匹配
        c = s.Cylinder(); p,d = canonical(c.Location().Coord(),c.Axis().Direction().Coord())
        values.extend([c.Radius(),*p,*d])
    return {'kind':kind+':'+orientation,'values':values,'area_mm2':props.Mass(),'centroid_mm':centroid}


def proposals_from_logits(semantic,affinity,bottom,threshold=0.5):
    """按官方特征级基准的贪心解码策略，从网络输出生成实例候选面组（不做 GUI 质心拆分）。

    参数：
        semantic (np.ndarray): 形状 (N, 25) 的逐面语义 logits。
        affinity (np.ndarray): 形状 (N, N) 的面间实例亲和概率矩阵（已过 sigmoid）。
        bottom (np.ndarray): 形状 (N,) 的逐面底面概率（已过 sigmoid）。
        threshold (float): 实例亲和矩阵二值化阈值，默认 0.5。

    返回：
        list[dict]: 过滤掉 stock（索引 24）后的候选特征实例列表，每项含 P 编号、类别与面索引。
    """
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
        # 组内所有面的语义 logits 求和后取最大值作为该实例的类别
        cls = int(semantic[ids].sum(axis=0).argmax())
        if cls==24:
            # 索引 24 为 stock（毛坯/基体面），不作为加工特征实例输出
            continue
        groups.append({'id':f'P{len(groups)+1:04d}','class':CLASSES[cls],
                       'aagnet_face_indices':ids,
                       'bottom_face_indices':[j for j in ids if bottom[j]>0.5]})
    return groups


def infer(source,repo,device):
    """对单个 STEP 文件执行完整的 AAG 提取、归一化校验与 AAGNet 网络推理。

    参数：
        source (Path): 输入 STEP 文件绝对路径。
        repo (Path): AAGNet 上游代码与权重目录。
        device (str): 运行设备（`cpu` 或 `cuda`）。

    返回：
        dict: 符合 `cdcy.aagnet-experiment.v1` 结构的推理结果字典，未经过几何规则验证。
    """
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
    # 复制到纯 ASCII 临时路径读取，规避 OCCT 7.5 读取含中文路径 STEP 文件可能失败的问题
    with tempfile.TemporaryDirectory(prefix='cdcy-aagnet-') as temp:
        local = Path(temp)/'input.step'; shutil.copyfile(source,local)
        ext = AAGExtractor(local,json.loads(schema.read_text()))
        raw = ext.load_body_from_step(); raw_graph = face_adjacency(Solid(raw))
        descriptors = {i:signature(raw_graph.nodes[i]['face'].topods_shape()) for i in raw_graph.nodes}
        raw_box = Solid(raw).exact_box(); center = raw_box.center(); scale = 2/raw_box.max_box_length()
        # 复用同一个已导入实体执行提取，避免二次导入导致内部拓扑面顺序发生潜在漂移
        ext.load_body_from_step = lambda: raw
        aag = ext.process()
        scaled_graph = face_adjacency(Solid(ext.body))
        assert list(raw_graph.nodes)==list(scaled_graph.nodes)==list(range(aag['graph']['num_nodes']))
        assert set(raw_graph.edges)==set(scaled_graph.edges)
        # 用几何量（类型/朝向、缩放后质心与面积）逐面验证上游单位盒归一化未打乱面索引
        for i in raw_graph.nodes:
            scaled = signature(scaled_graph.nodes[i]['face'].topods_shape()); original = descriptors[i]
            assert original['kind']==scaled['kind']
            assert np.allclose((np.array(original['centroid_mm'])-center)*scale,scaled['centroid_mm'],atol=1e-6)
            assert math.isclose(original['area_mm2']*scale*scale,scaled['area_mm2'],rel_tol=1e-6,abs_tol=1e-7)
        timings['extraction_seconds'] = time.monotonic()-start
        sample = standardization(load_one_graph(source.name,aag),load_statistics(str(stat_path)))
        graph = sample['graph'].to(device)
        # 拦截含 NaN/Inf 的非法图特征，防止上游 UV 网格退化污染推理结果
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
    """命令行入口：校验输出路径位于 work/ 内，执行推理并写出结果 JSON。"""
    for stream in (sys.stdout,sys.stderr):
        stream.reconfigure(encoding='utf-8',errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--repo',type=Path,default=ROOT/'tools/aagnet')
    parser.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    args = parser.parse_args()
    # 安全边界：试验推理输出必须落在 work/ 目录下，禁止覆盖正式数据目录
    if not args.output.resolve().is_relative_to(ROOT/'work'):
        parser.error('Experiment output must stay inside work/')
    result = infer(args.input.resolve(),args.repo.resolve(),args.device)
    write(args.output,result)
    print(f'OK: {args.input.name}: {len(result["faces"])} faces, {len(result["features"])} predicted instances')


if __name__=='__main__':
    main()
