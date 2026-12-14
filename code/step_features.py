"""基于 OpenCASCADE（OCP）的保守几何特征分组、跨内核面映射与 PMI 显式关联模块。

职责：
    1. 跨内核拓扑对齐：校验 Analysis Situs 导出的 `model.brep` 与 `aag.json`，通过解析面几何
       不变签名与双向唯一匹配将 Analysis Situs 面号映射到 OCP 读取的 STEP 面号；
    2. 保守特征验证：仅对满足严格几何与拓扑闭合条件的简单圆柱孔、圆柱轴段、长圆通槽/平底长圆型腔
       标记为 `validated_simple_geometry`，其余一律保留为 `needs_review` 候选；
    3. 人工复核验真：加载源文件 SHA-256 与面指纹双重绑定的 `cdcy.feature-review.v1` 复核记录，
       重新用 OCCT 几何核验沉孔、侧向开口沉孔、钻尖锥底盲孔、局部截断通孔、外凸缘及圆锥倒角；
    4. 显式 PMI 关联：仅按源 PMI 目标面与特征组成面的交集建立双向链接，不做任何 AI 或公差推断。

输入：
    - data：由 `extract_step.py` 提取的基础几何与 PMI 字典。
    - shape：对应的 OCCT `TopoDS_Shape` 实体。
    - result_path：Analysis Situs 探针输出的 `result.json`（同目录需含 `model.brep` 与 `aag.json`）。
    - review_path：可选的人工复核 JSON（`cdcy.feature-review.v1`）。

输出：
    - `associate()` 返回挂载于 `data['manufacturing']` 的完整制造特征字典；
    - `apply_reviews()` 原地更新 `data['manufacturing']` 并重算 PMI 关联。
"""
import hashlib
import json
import math
from pathlib import Path

from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepGProp import BRepGProp
from OCP.BRepTools import BRepTools
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE, TopAbs_VERTEX, TopAbs_SOLID, TopAbs_IN, TopAbs_OUT
from OCP.TopoDS import TopoDS, TopoDS_Shape
from OCP.gp import gp_Pnt
from extract_step import bounds, mapped, xyz


def dot(a, b):
    """计算两个三维向量的点积。"""
    return sum(x*y for x, y in zip(a, b))


def norm(v):
    """计算三维向量的欧几里得模长。"""
    return math.sqrt(dot(v, v))


def sub(a, b):
    """计算三维向量差 a - b。"""
    return [x-y for x, y in zip(a, b)]


def canonical_axis(point, direction):
    """将三维轴线规范化为唯一表示 (proj_point, unit_dir)，便于同轴性比较。

    处理原因：同一条圆柱/圆锥轴线在不同面或不同内核中可能方向相反，或参考点沿轴线平移；
    这里先规定首个绝对值大于 1e-10 的方向分量为正以统一符号，再将参考点投影到过原点且垂直于
    轴线的平面上（消除沿轴平移自由度）。前置假设：direction 已为单位向量。
    """
    d = list(direction)
    for component in d:
        if abs(component) > 1e-10:
            if component < 0:
                d = [-v for v in d]
            break
    return [point[i]-dot(point, d)*d[i] for i in range(3)], d


def close(a, b, tol=1e-5):
    """按相对容差 1e-9 与绝对容差 tol（默认 1e-5 mm）比较两个浮点数是否相等。"""
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=tol)


def signature(face):
    """计算解析面的几何与拓扑不变签名，用于跨内核面匹配与人工复核指纹校验。

    参数：
        face: OCCT `TopoDS_Face`。
    返回：
        (kind_with_orientation, values)：
        - 若面属于 5 类解析曲面（Plane/Cylinder/Cone/Sphere/Torus），返回带 `face.Orientation()`
          的类别标签及浮点数特征向量（面积、质心、包围盒、排序后的边长/边质心与顶点坐标，
          圆柱面额外附带半径与规范轴线）；
        - 非解析曲面（如 B 样条）返回 `(kind, None)`。
    """
    surf = BRepAdaptor_Surface(face)
    kind = surf.GetType().name.replace('GeomAbs_', '')
    if kind not in ('Plane', 'Cylinder', 'Cone', 'Sphere', 'Torus'):
        return kind, None
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    box = bounds(face)
    values = [props.Mass(), *xyz(props.CentreOfMass()), *box['min'], *box['max']]
    # 不同内核导出/导入时子边和子顶点的遍历顺序不固定，按 6 位小数取整后字典序排列以消除顺序差异
    for kind_enum in (TopAbs_EDGE, TopAbs_VERTEX):
        children = mapped(face, kind_enum)
        measures = []
        for i in range(1, children.Extent()+1):
            child = children.FindKey(i)
            if kind_enum == TopAbs_EDGE:
                prop = GProp_GProps()
                BRepGProp.LinearProperties_s(child, prop)
                measures.append([prop.Mass(), *xyz(prop.CentreOfMass())])
            else:
                measures.append(xyz(BRep_Tool.Pnt_s(TopoDS.Vertex_s(child))))
        values.append(children.Extent())
        for measure in sorted(measures, key=lambda row: tuple(round(v, 6) for v in row)):
            values.extend(measure)
    if kind == 'Cylinder':
        cyl = surf.Cylinder()
        p, d = canonical_axis(xyz(cyl.Location()), xyz(cyl.Axis().Direction()))
        values.extend([cyl.Radius(), *p, *d])
    # 将 TopoDS_Face 朝向编入类型标签：避免把内外法向相反的重合面误判为同一面
    return kind + ':' + face.Orientation().name, values


def face_fingerprint(face):
    """基于解析面签名生成 SHA-256 指纹（数值取 7 位小数），用于绑定人工复核记录防模型静默变更。"""
    kind, values = signature(face)
    if values is None:
        raise ValueError('Review fingerprints currently require analytic faces')
    payload = [kind, [round(value, 7) for value in values]]
    return hashlib.sha256(json.dumps(payload, separators=(',', ':')).encode()).hexdigest()


def conical_chamfer_geometry(data, shape, fid):
    """校验并测量单个圆锥倒角面的几何参数。

    参数：
        data: 几何提取结果字典。
        shape: OCCT 实体。
        fid: 待校验圆锥面在 OCP 中的 1-based 面编号。
    返回：
        包含规范轴线、端半径区间、轴向/径向退让、倒角半角与圆锥顶角、C 尺寸（仅 45° 时非空）
        及邻接同轴圆柱面编号的字典；不满足有限完整圆锥带条件时抛出 ValueError。
    """
    face=TopoDS.Face_s(mapped(shape,TopAbs_FACE).FindKey(fid))
    # restrict=True 使适配器参数域限定在面的 UV 边界内，以便准确采样两端 V 边界点
    surf=BRepAdaptor_Surface(face,True)
    if surf.GetType().name != 'GeomAbs_Cone':
        raise ValueError('Conical chamfer review requires a cone surface')
    cone=surf.Cone()
    angle=abs(cone.SemiAngle())
    if not 0 < angle < math.pi/2:
        raise ValueError('Invalid cone angle')
    p,d=canonical_axis(xyz(cone.Location()),xyz(cone.Axis().Direction()))
    u=(surf.FirstUParameter()+surf.LastUParameter())/2
    points=[xyz(surf.Value(u,v)) for v in (surf.FirstVParameter(),surf.LastVParameter())]
    ts=[dot(q,d) for q in points]
    radii=[norm(sub(q,[p[j]+t*d[j] for j in range(3)])) for q,t in zip(points,ts)]
    height,delta=abs(ts[1]-ts[0]),abs(radii[1]-radii[0])
    if min(radii)<=1e-5 or min(height,delta)<=1e-5 or not close(delta,height*math.tan(angle)):
        raise ValueError('Chamfer is not a finite conical strip')
    records={f['id']:f for f in data['faces']}
    edges={e['id']:e for e in data['edges']}
    rings=[e for e in (edges[i] for i in records[fid]['edge_ids']) if e.get('curve_type')=='Circle']
    sweeps=[]
    for radius,t in zip(radii,ts):
        matching=[e for e in rings if close(e['radius_mm'],radius) and
                  norm(sub(e['center_mm'],[p[j]+t*d[j] for j in range(3)]))<1e-5]
        if not matching:
            raise ValueError('Chamfer has no matching circular boundary')
        sweeps.append(sum(e['length_mm'] for e in matching)/radius)
    if not close(*sweeps) or not close(records[fid]['area_mm2'],sum(radii)/2*math.hypot(height,delta)*sweeps[0],1e-5):
        raise ValueError('Chamfer is an incomplete or irregular conical strip')
    mates=[]
    for i in records[fid]['adjacent_face_ids']:
        f=records[i]
        if f['surface_type']=='Cylinder':
            g=f['geometry']; q,e=canonical_axis(g['axis_point_mm'],g['axis_direction'])
            if norm(sub(p,q))<1e-5 and norm(sub(d,e))<1e-8 and any(close(g['radius_mm'],r) for r in radii):
                mates.append(i)
    if not mates:
        raise ValueError('Chamfer has no matching adjoining cylinder')
    return {'axis_point_mm':p,'axis_direction':d,'radius_bounds_mm':sorted(radii),
            'axial_setback_mm':height,'radial_setback_mm':delta,
            'chamfer_angle_deg':angle*180/math.pi,'cone_included_angle_deg':2*angle*180/math.pi,
            'angle_definition':'cone generatrix to axis; distinct from cone included angle',
            'c_size_mm':height if close(height,delta) and close(angle,math.pi/4) else None,
            'adjacent_cylindrical_face_ids':mates,'dimensions_source':'computed_from_geometry'}


def relink_pmi(data, features):
    """按面编号交集全量重建源 STEP PMI（尺寸、形位公差、基准）与特征列表之间的双向链接。

    说明：特征拆分、合并或人工复核完成后均需调用本函数；仅记录“源 PMI 目标面与特征面存在重叠”，
    绝不替多目标尺寸推断单个特征的加工公差。
    """
    for feature in features:
        feature['pmi_refs']=[]
        feature['design_tolerances']=None
    for kind in ('dimensions','geometric_tolerances','datums'):
        for item in data['pmi'][kind]:
            item['feature_links']=[]
            for target in item['targets']:
                for feature in features:
                    overlap=set(target['face_ids']) & set(feature['face_ids']+feature['support_face_ids'])
                    if not overlap:
                        continue
                    item['feature_links'].append({'feature_id':feature['id'],'role':target['role'],
                                                 'matched_face_ids':sorted(overlap),
                                                 'relation':'source_PMI_target_overlap_not_inferred_applicability'})
                    feature['pmi_refs'].append({'kind':kind,'label':item['label'],'role':target['role']})
                    if kind=='geometric_tolerances' or (kind=='dimensions' and
                            (item['plus_minus'] is not None or item['limits'] is not None or item['has_class_of_tolerance'])):
                        if feature['design_tolerances'] is None:
                            feature['design_tolerances']=[]
                        feature['design_tolerances'].append({'kind':kind,'label':item['label']})


def _open_end(data, shape, wall_ids, center, radius, direction):
    """校验圆柱孔口是否为完整闭合圆周且在邻接端面上确实开口。

    用 BRepClass_FaceClassifier 判定圆心落在每个邻接垂直平面之外（TopAbs_OUT），
    若为 TopAbs_IN 说明被平面封底而非开口。不满足时抛出 ValueError。
    """
    edges = mapped(shape, TopAbs_EDGE)
    faces = mapped(shape, TopAbs_FACE)
    records = {e['id']: e for e in data['edges']}
    face_records = {f['id']: f for f in data['faces']}
    ring = []
    for eid in {e for i in wall_ids for e in face_records[i]['edge_ids']}:
        e = records[eid]
        if (e.get('curve_type') == 'Circle' and close(e['radius_mm'], radius) and
                norm(sub(e['center_mm'], center)) < 1e-5 and
                abs(abs(dot(e['axis_direction'], direction))-1) < 1e-8):
            ring.append(e)
    if not close(sum(e['length_mm'] for e in ring), 2*math.pi*radius, 1e-5):
        raise ValueError('Reviewed compound hole mouth is incomplete')
    adjacent = {i for e in ring for i in e['face_ids'] if i not in wall_ids}
    if not adjacent:
        raise ValueError('Reviewed compound hole mouth has no surrounding face')
    for i in adjacent:
        f = face_records[i]
        if f['surface_type'] != 'Plane' or abs(dot(f['geometry']['surface_normal'], direction)) < 1-1e-8:
            raise ValueError('Reviewed compound hole mouth is not planar')
        if BRepClass_FaceClassifier(TopoDS.Face_s(faces.FindKey(i)), gp_Pnt(*center), 1e-6).State() != TopAbs_OUT:
            raise ValueError('Reviewed compound hole mouth is not open')


def reviewed_interrupted_hole(data, shape, ids, context_ids):
    """校验人工确认的“被铣削平面局部截断的贯通圆孔”，不要求孔壁为完整 360° 圆柱。

    参数：
        data: 几何提取结果字典。
        shape: OCCT 单实体。
        ids: 组成孔壁的内圆柱面编号列表。
        context_ids: 与孔壁相交且位于轴向区间内部的截断平面编号列表。
    校验要点：
        1. 内圆柱面（TopAbs_REVERSED）同轴等径且拓扑连通，残余面积严格小于完整圆柱包络；
        2. 轴线两端向外微偏 1e-4 mm 均在实体外部（TopAbs_OUT）；
        3. 用 BRepAlgoAPI_Common 求轴线段与实体的布尔交集，交集长度为 0 才确认贯通无材料阻挡。
    """
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    records={f['id']:f for f in data['faces']}
    if mapped(shape,TopAbs_SOLID).Extent()!=1 or not ids or not context_ids:
        raise ValueError('Interrupted hole requires one solid and explicit intersection context')
    if len(components(ids,{i:set(records[i]['adjacent_face_ids']) for i in ids}))!=1:
        raise ValueError('Interrupted hole wall faces are disconnected')
    first=records[ids[0]]['geometry']
    if 'radius_mm' not in first:
        raise ValueError('Interrupted hole requires cylinder walls')
    p,d=canonical_axis(first['axis_point_mm'],first['axis_direction'])
    radius=first['radius_mm']; ts=[]
    for fid in ids:
        f=records[fid]; g=f['geometry']
        if f['surface_type']!='Cylinder' or f['orientation']!='TopAbs_REVERSED':
            raise ValueError('Interrupted hole requires inner cylinder walls')
        q,e=canonical_axis(g['axis_point_mm'],g['axis_direction'])
        if norm(sub(p,q))>1e-5 or norm(sub(d,e))>1e-8 or not close(radius,g['radius_mm']):
            raise ValueError('Interrupted hole walls are not coaxial with equal radii')
        ts.extend(dot(point,d) for point in g['axial_endpoints_mm'])
    lo,hi=min(ts),max(ts)
    full=2*math.pi*radius*(hi-lo)
    measured=sum(records[i]['area_mm2'] for i in ids)
    if not 0 < measured < full-1e-5:
        raise ValueError('Wall geometry does not show the reported interruption')
    adjacent={j for i in ids for j in records[i]['adjacent_face_ids']}
    if any(i not in adjacent or records[i]['surface_type']!='Plane' for i in context_ids):
        raise ValueError('Reported milled plane is not adjacent to the hole wall')
    for i in context_ids:
        g=records[i]['geometry']; t=dot(g['point_mm'],d)
        if abs(dot(g['surface_normal'],d))<1-1e-8 or not lo+1e-5<t<hi-1e-5:
            raise ValueError('Reported milled step plane does not intersect the interior axial span')
    point=lambda t:[p[j]+t*d[j] for j in range(3)]
    a,b=point(lo-1e-4),point(hi+1e-4)
    for q in (a,b):
        if BRepClass3d_SolidClassifier(shape,gp_Pnt(*q),1e-7).State()!=TopAbs_OUT:
            raise ValueError('Hole axis does not exit the solid at both ends')
    axis=BRepBuilderAPI_MakeEdge(gp_Pnt(*a),gp_Pnt(*b)).Edge()
    common=BRepAlgoAPI_Common(shape,axis)
    if not common.IsDone():
        raise ValueError('Could not verify the through-hole axis')
    properties=GProp_GProps(); BRepGProp.LinearProperties_s(common.Shape(),properties)
    if properties.Mass()>1e-6:
        raise ValueError('Material blocks the reported through-hole axis')
    return {'radius_mm':radius,'diameter_mm':2*radius,'axis_point_mm':p,'axis_direction':d,
            'axial_endpoints_mm':[point(lo),point(hi)],'nominal_axial_extent_mm':hi-lo,
            'depth_mm':None,'wall_condition':'locally_interrupted_by_milled_surface',
            'intersection_context_face_ids':context_ids,'remaining_wall_area_mm2':measured,
            'full_cylinder_envelope_area_mm2':full,
            'through_verification':'both axial endpoints outside; no solid material along axis segment',
            'process_history_source':'user_report; geometry verifies intersection, not machining chronology',
            'depth_note':'Axial envelope is not a uniform full-wall depth or a recommended drilling travel.'}


def reviewed_external_flange(data, shape, ids, record):
    """校验并测量人工确认的凸缘外圆柱壁（TopAbs_FORWARD），不推断含倒角/槽的总厚度。

    参数：
        data: 几何提取结果字典。
        shape: OCCT 单实体。
        ids: 组成凸缘外壁的圆柱面编号列表。
        record: 人工复核记录字典（需提供 diameter_mm 与 upper/lower 的 flange_position）。
    """
    records = {f['id']: f for f in data['faces']}
    if mapped(shape,TopAbs_SOLID).Extent() != 1 or not ids:
        raise ValueError('Flange confirmation requires one solid and external walls')
    if any(records[i]['surface_type'] != 'Cylinder' or
           records[i]['orientation'] != 'TopAbs_FORWARD' for i in ids):
        raise ValueError('Flange confirmation requires outer cylinder walls')
    first = records[ids[0]]['geometry']
    radius = first['radius_mm']
    p,d = canonical_axis(first['axis_point_mm'],first['axis_direction'])
    ts = []
    for i in ids:
        g = records[i]['geometry']
        q,e = canonical_axis(g['axis_point_mm'],g['axis_direction'])
        if norm(sub(p,q)) > 1e-5 or norm(sub(d,e)) > 1e-8 or not close(radius,g['radius_mm']):
            raise ValueError('Flange walls must be coaxial with equal radii')
        ts.extend(dot(v,d) for v in g['axial_endpoints_mm'])
    if len(components(ids,{i:set(records[i]['adjacent_face_ids']) for i in ids})) != 1:
        raise ValueError('Flange wall group is disconnected')
    diameter = record.get('diameter_mm')
    if isinstance(diameter,bool) or not isinstance(diameter,(int,float)) or not math.isfinite(diameter) or not close(diameter,2*radius):
        raise ValueError('Confirmed flange diameter disagrees with geometry')
    if record.get('flange_position') not in ('upper','lower'):
        raise ValueError('Flange position must be explicitly reported')
    lo,hi = min(ts),max(ts)
    area = sum(records[i]['area_mm2'] for i in ids)
    full = 2*math.pi*radius*(hi-lo)
    if hi-lo <= 1e-5 or area <= 0 or area > full+1e-5:
        raise ValueError('Flange walls have invalid area or axial range')
    slot = record.get('slot_present')
    if slot is not None and not isinstance(slot,bool):
        raise ValueError('Reported slot presence must be boolean')
    return {'radius_mm':radius,'diameter_mm':2*radius,'axis_point_mm':p,'axis_direction':d,
            'axial_endpoints_mm':[[p[j]+t*d[j] for j in range(3)] for t in (lo,hi)],
            'axial_span_mm':hi-lo,'flange_total_thickness_mm':None,'depth_mm':None,
            'flange_position':record['flange_position'],
            'position_source':'user_report; upper/lower are user viewing labels',
            'slot_present':slot,'slot_presence_source':'user_report' if slot is not None else None,
            'remaining_wall_area_mm2':area,'full_cylinder_envelope_area_mm2':full,
            'wall_condition':'complete_cylindrical_band' if close(area,full) else 'partial_or_intersected',
            'dimensions_source':'computed_from_geometry',
            'dimension_note':'Axial span covers cylinder walls only; total flange thickness including chamfers and slots is unspecified.'}


def reviewed_open_counterbore(data, shape, ids, context_ids):
    """校验人工确认的“侧向开口沉孔”：完整小径导孔 + 侧向开口恒定圆弧大径沉孔 + 共享垂直台阶面。

    返回：(geometry_dict, component_roles_dict)。
    校验要点：大径沉孔两端弧长扫角与侧壁面积需一致，且构造名义大孔圆柱与实体做布尔交
    （BRepAlgoAPI_Common）后的体积必须为 0，确保侧开口方向无凸台或材料阻挡。
    """
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir
    records = {f['id']: f for f in data['faces']}
    faces = mapped(shape, TopAbs_FACE)
    if mapped(shape, TopAbs_SOLID).Extent() != 1 or len(context_ids) != 1 or len(ids) < 2:
        raise ValueError('Open counterbore requires one solid, walls and one floor context')
    groups = {}
    first = records[ids[0]]['geometry']
    p, d = canonical_axis(first['axis_point_mm'], first['axis_direction'])
    for fid in ids:
        f = records[fid]; g = f['geometry']
        if f['surface_type'] != 'Cylinder' or f['orientation'] != 'TopAbs_REVERSED':
            raise ValueError('Open counterbore requires inner cylinder walls')
        q, e = canonical_axis(g['axis_point_mm'], g['axis_direction'])
        if norm(sub(p,q)) > 1e-5 or norm(sub(d,e)) > 1e-8:
            raise ValueError('Open counterbore walls are not coaxial')
        key = round(g['radius_mm'], 7)
        group = groups.setdefault(key, {'radius':g['radius_mm'], 'ids':[], 'ts':[]})
        group['ids'].append(fid)
        group['ts'].extend(dot(v,d) for v in g['axial_endpoints_mm'])
    if len(groups) != 2:
        raise ValueError('Open counterbore requires two diameters')
    small, large = sorted(groups.values(), key=lambda g:g['radius'])
    for g in (small, large):
        g['lo'], g['hi'] = min(g['ts']), max(g['ts'])
        g['length'] = g['hi']-g['lo']
        g['area'] = sum(records[i]['area_mm2'] for i in g['ids'])
        if g['length'] <= 1e-5:
            raise ValueError('Open counterbore has no axial length')
    if not close(small['area'],2*math.pi*small['radius']*small['length']):
        raise ValueError('Open counterbore pilot wall is incomplete')
    if not 1e-5 < large['area'] < 2*math.pi*large['radius']*large['length']-1e-5:
        raise ValueError('Open counterbore large wall must be partial')
    floor_id = context_ids[0]; floor = records[floor_id]
    if floor['surface_type'] != 'Plane' or abs(dot(floor['geometry']['surface_normal'],d)) < 1-1e-8:
        raise ValueError('Open counterbore floor is not perpendicular to axis')
    t = dot(floor['geometry']['point_mm'],d)
    if not close(max(small['lo'],large['lo']),min(small['hi'],large['hi'])) or not close(max(small['lo'],large['lo']),t):
        raise ValueError('Open counterbore walls do not meet at the floor')
    if not set(ids).issubset(floor['adjacent_face_ids']):
        raise ValueError('Open counterbore floor does not join all walls')
    point = lambda s: [p[j]+s*d[j] for j in range(3)]
    mouths = [max((g['lo'],g['hi']),key=lambda s:abs(s-t)) for g in (small,large)]
    _open_end(data,shape,small['ids'],point(mouths[0]),small['radius'],d)
    _open_end(data,shape,small['ids'],point(t),small['radius'],d)
    # Both ends of the partial wall must have matching circular arcs. Their
    # sweep and area rule out intersected or tapered patches of a different shape.
    edges = {e['id']:e for e in data['edges']}
    sweeps = []
    for s in (t,mouths[1]):
        rings = [edges[eid] for eid in {e for i in large['ids'] for e in records[i]['edge_ids']}
                 if edges[eid].get('curve_type') == 'Circle'
                 and close(edges[eid]['radius_mm'],large['radius'])
                 and norm(sub(edges[eid]['center_mm'],point(s))) < 1e-5]
        sweeps.append(sum(e['length_mm'] for e in rings)/large['radius'])
    if not close(*sweeps) or not close(large['area'],sweeps[0]*large['radius']*large['length']):
        raise ValueError('Open counterbore wall is not a constant axial arc')
    # The nominal large cylinder must be entirely void, including the side
    # opening; a retained boss or material obstruction cannot pass this check.
    cutter = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*point(large['lo'])),gp_Dir(*d)),
                                      large['radius'],large['length']).Shape()
    common = BRepAlgoAPI_Common(shape,cutter)
    if not common.IsDone():
        raise ValueError('Could not verify open counterbore clearance')
    props = GProp_GProps(); BRepGProp.VolumeProperties_s(common.Shape(),props)
    if abs(props.Mass()) > 1e-5:
        raise ValueError('Material blocks the nominal open counterbore')
    return ({'axis_point_mm':p,'axis_direction':d,
             'pilot_diameter_mm':2*small['radius'],'counterbore_diameter_mm':2*large['radius'],
             'counterbore_depth_mm':large['length'],'pilot_segment_length_mm':small['length'],
             'total_depth_mm':small['length']+large['length'],'shoulder_center_mm':point(t),
             'pilot_exit_center_mm':point(mouths[0]),'counterbore_entry_center_mm':point(mouths[1]),
             'wall_condition':'side_open','remaining_wall_sweep_deg':math.degrees(sweeps[0]),
             'shoulder_context_face_ids':context_ids,'dimensions_source':'computed_from_geometry',
             'depth_note':'Axial extent from floor to mouth; large wall is not a full circle.'},
            {'pilot_wall':small['ids'],'counterbore_wall':large['ids']})


def reviewed_hole(data, shape, ids, kind):
    """校验人工确认的完整复合孔：平底沉孔（counterbore）或钻尖锥底盲孔（drill_point_blind_hole）。

    参数：
        data: 几何提取结果字典。
        shape: OCCT 单实体。
        ids: 人工确认归属该复合孔的全部面编号（圆柱壁 + 台阶平面或锥底面）。
        kind: `'counterbore'` 或 `'drill_point_blind_hole'`。
    返回：
        (geometry_dict, component_roles_dict)；任何同轴度、面积闭合、端口开闭或实体封闭性不符均抛异常。
    """
    faces = mapped(shape, TopAbs_FACE)
    records = {f['id']: f for f in data['faces']}
    cylinders = [i for i in ids if records[i]['surface_type'] == 'Cylinder']
    planes = [i for i in ids if records[i]['surface_type'] == 'Plane']
    cones = [i for i in ids if records[i]['surface_type'] == 'Cone']
    if mapped(shape, TopAbs_SOLID).Extent() != 1 or not cylinders:
        raise ValueError('Reviewed compound hole requires one solid and cylinder walls')
    first = records[cylinders[0]]['geometry']
    p, d = canonical_axis(first['axis_point_mm'], first['axis_direction'])
    groups = []
    for i in cylinders:
        g = records[i]['geometry']
        q, direction = canonical_axis(g['axis_point_mm'], g['axis_direction'])
        if norm(sub(p,q)) > 1e-5 or norm(sub(d,direction)) > 1e-8 or faces.FindKey(i).Orientation().name != 'TopAbs_REVERSED':
            raise ValueError('Reviewed cylinder walls are not coaxial inner surfaces')
        group = next((a for a in groups if close(a['radius'], g['radius_mm'])), None)
        if group is None:
            group = {'radius':g['radius_mm'], 'ids':[], 'ts':[]}; groups.append(group)
        group['ids'].append(i)
        group['ts'].extend(dot(point,d) for point in g['axial_endpoints_mm'])
    for group in groups:
        group['lo'], group['hi'] = min(group['ts']), max(group['ts'])
        group['length'] = group['hi']-group['lo']
        expected = 2*math.pi*group['radius']*group['length']
        if group['length'] <= 1e-5 or not close(sum(records[i]['area_mm2'] for i in group['ids']), expected, max(1e-5,expected*1e-7)):
            raise ValueError('Reviewed cylinder walls do not form a complete circular segment')
    point = lambda t: [p[j]+t*d[j] for j in range(3)]
    geo = {'axis_point_mm':p, 'axis_direction':d}
    if kind == 'counterbore':
        if len(groups) != 2 or len(planes) != 1 or cones or len(ids) != len(cylinders)+1:
            raise ValueError('Counterbore requires two cylinder diameters and one annular shoulder')
        small, large = sorted(groups, key=lambda g:g['radius'])
        shoulder = planes[0]
        f = records[shoulder]
        t = dot(f['geometry']['point_mm'],d)
        if abs(dot(f['geometry']['surface_normal'],d)) < 1-1e-8:
            raise ValueError('Counterbore shoulder is not perpendicular to its axis')
        expected = math.pi*(large['radius']**2-small['radius']**2)
        if not close(f['area_mm2'],expected,1e-5) or norm(sub(f['centroid_mm'],point(t))) > 1e-5:
            raise ValueError('Counterbore shoulder is not the matching full annulus')
        if set(f['adjacent_face_ids']) != set(cylinders):
            raise ValueError('Counterbore shoulder is not bounded by exactly the supplied walls')
        if not close(max(small['lo'],large['lo']),min(small['hi'],large['hi'])) or not close(max(small['lo'],large['lo']),t):
            raise ValueError('Counterbore cylinder segments do not meet at the shoulder')
        mouths = []
        for group in (small,large):
            other = max((group['lo'],group['hi']), key=lambda value:abs(value-t))
            _open_end(data,shape,group['ids'],point(other),group['radius'],d)
            mouths.append(point(other))
        geo.update(pilot_diameter_mm=2*small['radius'], counterbore_diameter_mm=2*large['radius'],
                   counterbore_depth_mm=large['length'], pilot_segment_length_mm=small['length'],
                   total_depth_mm=small['length']+large['length'], shoulder_center_mm=point(t),
                   pilot_exit_center_mm=mouths[0], counterbore_entry_center_mm=mouths[1])
        roles = {'pilot_wall':small['ids'], 'counterbore_wall':large['ids'], 'shoulder':[shoulder]}
    elif kind == 'drill_point_blind_hole':
        if len(groups) != 1 or not cones or planes or len(ids) != len(cylinders)+len(cones):
            raise ValueError('Drill-bottom hole requires one diameter and cone bottom faces')
        group = groups[0]
        apex, angle = None, None
        for i in cones:
            surface = BRepAdaptor_Surface(TopoDS.Face_s(faces.FindKey(i))).Cone()
            q, direction = canonical_axis(xyz(surface.Location()),xyz(surface.Axis().Direction()))
            tip, semi = xyz(surface.Apex()), abs(surface.SemiAngle())
            if norm(sub(p,q)) > 1e-5 or norm(sub(d,direction)) > 1e-8 or not 0 < semi < math.pi/2:
                raise ValueError('Cone bottom is not coaxial with the hole')
            if apex is not None and (norm(sub(apex,tip)) > 1e-5 or not close(angle,semi)):
                raise ValueError('Cone bottom patches disagree')
            if set(records[i]['adjacent_face_ids']) - set(ids):
                raise ValueError('Cone bottom intersects other geometry')
            apex, angle = tip, semi
        tip_t = dot(apex,d)
        if group['lo'] <= tip_t <= group['hi']:
            raise ValueError('Drill tip lies inside the cylinder span')
        joint = min((group['lo'],group['hi']),key=lambda t:abs(t-tip_t))
        mouth = max((group['lo'],group['hi']),key=lambda t:abs(t-tip_t))
        tip_height = abs(tip_t-joint)
        if not close(tip_height,group['radius']/math.tan(angle)):
            raise ValueError('Drill tip height does not match radius and angle')
        expected = math.pi*group['radius']*math.hypot(group['radius'],tip_height)
        if not close(sum(records[i]['area_mm2'] for i in cones),expected,max(1e-5,expected*1e-7)):
            raise ValueError('Cone bottom is incomplete')
        _open_end(data,shape,cylinders,point(mouth),group['radius'],d)
        # 在钻尖顶点外侧沿轴线深入 1e-4 mm 采样，必须落于实体内部（TopAbs_IN）以确认盲孔底部封闭
        probe = [apex[j]+(1 if tip_t>joint else -1)*1e-4*d[j] for j in range(3)]
        if BRepClass3d_SolidClassifier(shape,gp_Pnt(*probe),1e-7).State() != TopAbs_IN:
            raise ValueError('Drill-bottom hole is not closed beyond the tip')
        # 必须存在真实的圆柱面与圆锥面共享拓扑邻接边，避免把仅恰好同轴的分离特征误合并
        # Require a real shared cylinder/cone junction, not merely matching axes.
        if not any(set(records[i]['adjacent_face_ids']) & set(cones) for i in cylinders):
            raise ValueError('Cone bottom is disconnected from cylinder walls')
        geo.update(diameter_mm=2*group['radius'], cylindrical_depth_mm=group['length'],
                   drill_point_angle_deg=2*angle*180/math.pi, drill_point_height_mm=tip_height,
                   total_depth_to_tip_mm=group['length']+tip_height,
                   entry_center_mm=point(mouth), cylinder_bottom_center_mm=point(joint), tip_mm=apex)
        roles = {'cylindrical_wall':cylinders, 'drill_point_bottom':cones}
    else:
        raise ValueError('Unsupported compound hole review')
    return geo, roles


def apply_reviews(data, shape, review_path):
    """加载并应用绑定源文件哈希与面指纹的人工复核记录（cdcy.feature-review.v1）。

    设计要点：
        1. 先校验复核文件 schema 与 `source_sha256` 严格匹配，防止旧复核误用于修改后的 STEP；
        2. 逐条验证每张面的解析指纹与完整几何约束，全部通过后再统一写回 `data['manufacturing']`
           （全有或全无，避免中途报错导致数据结构半更新）；
        3. 写回后调用 `relink_pmi` 重建 PMI 双向链接并刷新统计计数。
    """
    path = Path(review_path)
    raw = json.loads(path.read_text(encoding='utf-8-sig'))
    if raw.get('schema') != 'cdcy.feature-review.v1':
        raise ValueError('Unsupported review schema')
    if raw.get('source_sha256', '').lower() != data['source']['sha256'].lower():
        raise ValueError('Review is stale or belongs to another STEP')
    manufacturing = data.get('manufacturing')
    if manufacturing is None:
        raise ValueError('Human feature review requires Analysis Situs feature association')
    mapping = manufacturing['face_mapping']['analysis_situs_to_geometry']
    faces = mapped(shape, TopAbs_FACE)
    seen = set()
    pending = []
    compound_pending = []
    for record in raw['confirmations']:
        if record.get('decision') != 'confirmed' or record.get('confirmed_by') != 'user':
            raise ValueError('Unsupported or unattributed review decision')
        if record.get('type') in ('counterbore', 'drill_point_blind_hole','interrupted_through_hole','open_counterbore','external_cylindrical_flange'):
            asi_ids = record['analysis_situs_face_ids']
            if not asi_ids or len(set(asi_ids)) != len(asi_ids):
                raise ValueError('Compound review has missing or duplicate face IDs')
            ids = []
            for asi_id in asi_ids:
                fid = mapping.get(asi_id)
                if fid is None or fid in seen:
                    raise ValueError('Compound review face is unmapped or confirmed more than once')
                if face_fingerprint(TopoDS.Face_s(faces.FindKey(fid))) != record['face_fingerprints'][str(asi_id)]:
                    raise ValueError('Reviewed face geometry changed; confirmation must be renewed')
                ids.append(fid); seen.add(fid)
            donors = [f for f in manufacturing['features'] if set(f['face_ids']) & set(ids)]
            if (not donors or any(set(f['face_ids'])-set(ids) or f['status']=='human_confirmed' for f in donors)
                    or {i for f in donors for i in f['face_ids']} != set(ids)):
                raise ValueError('Compound review must cover complete existing candidate/segment records')
            if record['type']=='external_cylindrical_flange':
                if len(donors)!=1 or donors[0]['type']!='shaft_candidate' or donors[0]['status']!='needs_review':
                    raise ValueError('Flange confirmation must cover one unresolved shaft candidate')
                geometry=reviewed_external_flange(data,shape,sorted(ids),record)
                roles={'external_cylindrical_wall':sorted(ids)}
                anchor_ids=ids
            elif record['type'] in ('interrupted_through_hole','open_counterbore'):
                contexts=[]
                for asi in record['analysis_situs_context_face_ids']:
                    context=mapping.get(asi)
                    if context is None or face_fingerprint(TopoDS.Face_s(faces.FindKey(context)))!=record['context_face_fingerprints'][str(asi)]:
                        raise ValueError('Reviewed intersection context changed')
                    contexts.append(context)
                if record['type']=='open_counterbore':
                    geometry,roles=reviewed_open_counterbore(data,shape,sorted(ids),contexts)
                    anchor_ids=roles['counterbore_wall']
                else:
                    geometry=reviewed_interrupted_hole(data,shape,sorted(ids),contexts)
                    radius=record['radius_mm']
                    if isinstance(radius,bool) or not isinstance(radius,(float,int)) or not math.isfinite(radius) or not close(radius,geometry['radius_mm']):
                        raise ValueError('Confirmed radius disagrees with measured geometry')
                    roles={'cylindrical_wall':sorted(ids)}
                    anchor_ids=ids
            else:
                geometry, roles = reviewed_hole(data,shape,sorted(ids),record['type'])
                anchor_ids = roles.get('shoulder',roles.get('drill_point_bottom'))
            anchors = [f for f in donors if set(f['face_ids']) == set(anchor_ids)]
            if len(anchors) != 1:
                raise ValueError('Compound review has no unique shoulder/bottom candidate')
            compound_pending.append((record,donors,anchors[0],geometry,roles,sorted(ids)))
            continue
        if record.get('type') not in ('internal_fillet','external_fillet','conical_chamfer'):
            raise ValueError('Unsupported or unattributed review decision')
        asi_id = record['analysis_situs_face_id']
        fid = mapping.get(asi_id)
        if fid is None or fid in seen:
            raise ValueError('Review face is unmapped or confirmed more than once')
        seen.add(fid)
        face = TopoDS.Face_s(faces.FindKey(fid))
        if face_fingerprint(face) != record['face_fingerprint']:
            raise ValueError('Reviewed face geometry changed; confirmation must be renewed')
        geom = data['faces'][fid-1]['geometry']
        if record['type']=='conical_chamfer':
            geometry=conical_chamfer_geometry(data,shape,fid)
            if 'reported_cone_included_angle_deg' in record and not close(record['reported_cone_included_angle_deg'],geometry['cone_included_angle_deg']):
                raise ValueError('Reported cone included angle disagrees with geometry')
        else:
            radius = record['radius_mm']
            if (isinstance(radius, bool) or not isinstance(radius, (float, int)) or
                    not math.isfinite(radius) or radius <= 0 or not close(radius, geom.get('radius_mm', -1))):
                raise ValueError('Confirmed radius disagrees with measured geometry')
            expected_orientation='TopAbs_REVERSED' if record['type']=='internal_fillet' else 'TopAbs_FORWARD'
            if data['faces'][fid-1]['surface_type'] != 'Cylinder' or face.Orientation().name != expected_orientation:
                raise ValueError('Confirmed fillet inner/outer orientation disagrees with geometry')
            geometry={key:geom[key] for key in ('radius_mm','axial_span_mm','axis_point_mm','axis_direction','axial_endpoints_mm')}
        matches = [f for f in manufacturing['features'] if fid in f['face_ids'] and
                   f['type'] == 'blend_candidate_group' and f['status'] == 'needs_review']
        if len(matches) != 1:
            raise ValueError('Review no longer corresponds to one unresolved blend candidate')
        pending.append((matches[0], record, geometry, fid))
    next_id=max((int(f['id'][1:]) for f in manufacturing['features'] if f['id'][1:].isdigit()),default=0)+1
    by_group={}
    for feature,record,geometry,fid in pending:
        by_group.setdefault(feature['id'],[]).append((record,geometry,fid))
    for group_id,decisions in by_group.items():
        original=next(f for f in manufacturing['features'] if f['id']==group_id)
        remainder=sorted(set(original['face_ids'])-{fid for _,_,fid in decisions})
        replacements=[]
        if remainder:
            replacements.append({**original,'face_ids':remainder,
                                 'geometry':{'note':'Remaining unconfirmed faces of a split candidate group'},
                                 'supersedes_feature_ids':[group_id]})
        for record,geometry,fid in sorted(decisions,key=lambda item:item[2]):
            if not replacements:
                new_id=group_id
            else:
                new_id=f'F{next_id:04d}'; next_id+=1
            replacements.append({'id':new_id,'type':record['type'],'status':'human_confirmed',
                                 'face_ids':[fid],'support_face_ids':[], 'geometry':geometry,
                                 'source_command':original['source_command'] if 'source_command' in original else 'human_review',
                                 'supersedes_feature_ids':[group_id], 'issues':[],
                                 'automatic_issues_before_review':list(original['issues']),
                                 'human_confirmation':record,'pmi_refs':[],'design_tolerances':None})
        index=manufacturing['features'].index(original)
        manufacturing['features'][index:index+1]=replacements
    for record,donors,anchor,geometry,roles,ids in compound_pending:
        replaced = {f['id'] for f in donors}
        feature = {'id':anchor['id'], 'type':record['type'], 'status':'human_confirmed',
                   'face_ids':ids, 'support_face_ids':[], 'component_roles':roles,
                   'geometry':geometry, 'source_command':'human_review_with_geometric_validation',
                   'supersedes_feature_ids':sorted(replaced), 'issues':[],
                   'automatic_issues_before_review':sorted({i for f in donors for i in f['issues']}),
                   'human_confirmation':record,
                   'confirmation_scope':'User confirms structure type; grouping and dimensions are computed and checked.',
                   'pmi_refs':[], 'design_tolerances':None}
        if record['type']=='interrupted_through_hole':
            feature['type']='through_hole'
        for key in ('pmi_refs','design_tolerances'):
            values = [v for f in donors for v in (f.get(key) or [])]
            unique = {json.dumps(v,sort_keys=True):v for v in values}
            feature[key] = list(unique.values()) or ([] if key=='pmi_refs' else None)
        manufacturing['features'] = [feature if f['id']==anchor['id'] else f
                                      for f in manufacturing['features'] if f['id']==anchor['id'] or f['id'] not in replaced]
        for kind in ('dimensions','geometric_tolerances','datums'):
            for item in data['pmi'][kind]:
                for relation in item.get('feature_links',[]):
                    if relation['feature_id'] in replaced:
                        relation['feature_id'] = feature['id']
    manufacturing['summary']['feature_records'] = len(manufacturing['features'])
    relink_pmi(data,manufacturing['features'])
    manufacturing['summary']['validated_simple_features'] = sum(f['status']=='validated_simple_geometry' for f in manufacturing['features'])
    manufacturing['summary']['human_confirmed'] = sum(f['status']=='human_confirmed' for f in manufacturing['features'])
    manufacturing['summary']['needs_review'] = sum(f['status'] == 'needs_review' for f in manufacturing['features'])
    manufacturing['review_application'] = {'review_file': path.name,
                                         'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def match_faces(source_faces, target_faces):
    """通过双向唯一的解析面几何签名建立跨内核面映射（source_index -> target_index）。

    为什么要这样处理：
        Analysis Situs 导出的 BREP 与 Python OCP 直接读取同一 STEP 得到的面序号往往完全不同，
        绝对不能按索引号直接对应；只有当源面 i 仅匹配目标面 j、且目标面 j 也仅被源面 i 匹配时
        才接受映射，任何重名/对称歧义面均保留在 unresolved 中交由下游显式报告。
    返回：
        (matched_dict, unresolved_dict)。
    """
    source = {i: signature(TopoDS.Face_s(source_faces.FindKey(i))) for i in range(1, source_faces.Extent()+1)}
    target = {i: signature(TopoDS.Face_s(target_faces.FindKey(i))) for i in range(1, target_faces.Extent()+1)}
    options = {}
    for i, (kind, values) in source.items():
        options[i] = []
        if values is None:
            continue
        for j, (other_kind, other_values) in target.items():
            if kind == other_kind and other_values is not None and len(values) == len(other_values):
                if all(close(a, b) for a, b in zip(values, other_values)):
                    options[i].append(j)
    result = {}
    for i, choices in options.items():
        if len(choices) == 1 and sum(choices[0] in candidates for candidates in options.values()) == 1:
            result[i] = choices[0]
    return result, {i: choices for i, choices in options.items() if i not in result}


def adjacency(shape):
    """提取 OCCT 实体的无向面邻接对集合 `{(fa, fb)}`（基于共享边），用于校验 BREP 与 AAG 拓扑一致性。"""
    faces, edges = mapped(shape, TopAbs_FACE), mapped(shape, TopAbs_EDGE)
    incident = {i: set() for i in range(1, edges.Extent()+1)}
    for i in range(1, faces.Extent()+1):
        local = mapped(faces.FindKey(i), TopAbs_EDGE)
        for j in range(1, local.Extent()+1):
            incident[edges.FindIndex(local.FindKey(j))].add(i)
    return {tuple(sorted((a, b))) for fs in incident.values() for a in fs for b in fs if a != b}


def load_candidates(data, shape, result_path):
    """读取 Analysis Situs 探测结果并将候选面安全映射为 OCP 几何面号。

    参数：
        data: 几何提取结果字典。
        shape: OCP 读取的 STEP 实体。
        result_path: `analysis_situs_probe.ps1` 生成的 `result.json` 路径。
    校验链：
        STEP SHA-256 -> model.brep/aag.json 文件 SHA-256 -> BREP 与 AAG 面数量/邻接图/解析曲面类型一致
        -> 双向唯一面签名跨内核映射。
    返回：
        (candidate_sets_by_cmd, face_mapping_metadata)。
    """
    path = Path(result_path)
    raw = json.loads(path.read_text(encoding='utf-8-sig'))
    if raw['source_sha256'].lower() != data['source']['sha256'].lower():
        raise ValueError('Candidate JSON belongs to a different source STEP')
    if not raw['shape_valid']:
        raise ValueError('Analysis Situs marked the input geometry invalid')
    exports = raw.get('geometry_export')
    if not exports:
        raise ValueError('Re-run Analysis Situs probe with -ExportGeometry; face indices alone are insufficient')
    for filename, key in (('model.brep', 'brep_sha256'), ('aag.json', 'aag_sha256')):
        if hashlib.sha256((path.parent/filename).read_bytes()).hexdigest() != exports[key].lower():
            raise ValueError(f'Export integrity check failed: {filename}')
    exported = TopoDS_Shape()
    if not BRepTools.Read_s(exported, str(path.parent/'model.brep'), BRep_Builder()):
        raise ValueError('Cannot read exported BREP')
    exported_faces = mapped(exported, TopAbs_FACE)
    graph = json.loads((path.parent/'aag.json').read_text())
    if set(map(int, graph['nodes'])) != set(range(1, exported_faces.Extent()+1)):
        raise ValueError('AAG face count differs from exported BREP')
    if adjacency(exported) != {tuple(sorted((int(arc[0]), int(arc[1])))) for arc in graph['arcs']}:
        raise ValueError('AAG face indices differ from exported BREP adjacency')
    for i in range(1, exported_faces.Extent()+1):
        kind = BRepAdaptor_Surface(TopoDS.Face_s(exported_faces.FindKey(i))).GetType().name.replace('GeomAbs_', '').lower()
        if kind in ('plane', 'cylinder', 'cone', 'sphere', 'torus') and graph['nodes'][str(i)]['surface'].lower() != kind:
            raise ValueError('AAG and exported BREP surface types differ')
    face_mapping, unresolved = match_faces(exported_faces, mapped(shape, TopAbs_FACE))
    sets = {}
    unmapped_candidates = {}
    for cmd, result in raw['recognition'].items():
        ids = result['face_ids']
        if any(i not in range(1, exported_faces.Extent()+1) for i in ids):
            raise ValueError('Invalid candidate face index')
        sets[cmd] = {face_mapping[i] for i in ids if i in face_mapping}
        unmapped_candidates[cmd] = [i for i in ids if i not in face_mapping]
    return sets, {'method': 'BREP/AAG topology check and reciprocal unique analytic face signatures',
                  'analysis_situs_to_geometry': face_mapping,
                  'unresolved_analysis_situs_faces': unresolved,
                  'unmapped_candidates': unmapped_candidates,
                  'matching_linear_tolerance_mm': 1e-5}


def components(ids, neighbors, compatible=lambda a, b: True):
    """在邻接图上按兼容谓词求连通分量，始终从最小未访问节点出发以保证分组顺序确定性。"""
    remaining = set(ids)
    groups = []
    while remaining:
        seed = min(remaining)
        stack, group = [seed], set()
        while stack:
            i = stack.pop()
            if i not in remaining:
                continue
            remaining.remove(i)
            group.add(i)
            stack.extend(j for j in neighbors[i] if j in remaining and compatible(i, j))
        groups.append(sorted(group))
    return groups


def cylindrical_feature(ids, data, shape, is_hole):
    """保守校验一组同轴等径圆柱面是否构成简单通孔、平底盲孔或圆柱轴段。

    参数：
        ids: 同轴等径且连通的圆柱面编号列表。
        data: 几何提取结果字典。
        shape: OCCT 实体。
        is_hole: True 表示按孔（内壁）校验，False 表示按轴段（外壁）校验。
    返回：
        特征记录字典；若存在任何几何/拓扑疑点则将 status 置为 `needs_review` 并在 `issues` 中记录原因。
    """
    faces = mapped(shape, TopAbs_FACE)
    records = {f['id']: f for f in data['faces']}
    edges = {e['id']: e for e in data['edges']}
    edge_shapes = mapped(shape, TopAbs_EDGE)
    first = records[ids[0]]['geometry']
    p, d = canonical_axis(first['axis_point_mm'], first['axis_direction'])
    radius = first['radius_mm']
    ts = [dot(point, d) for i in ids for point in records[i]['geometry']['axial_endpoints_mm']]
    lo, hi = min(ts), max(ts)
    ends = [[p[j]+t*d[j] for j in range(3)] for t in (lo, hi)]
    issues, supports = [], set()
    if mapped(shape, TopAbs_SOLID).Extent() != 1:
        issues.append('not_a_single_solid')
    for i in ids:
        face = TopoDS.Face_s(faces.FindKey(i))
        # OCCT 解析圆柱参数化法向（D1u × D1v）默认指向径向外侧，
        # 因此实体内孔壁在 TopoDS_Face 上表现为 TopAbs_REVERSED，外圆柱轴面为 TopAbs_FORWARD。
        # Analytic cylinder D1 normal agrees with radial direction before face orientation.
        inward = face.Orientation().name == 'TopAbs_REVERSED'
        if inward != is_hole:
            issues.append('candidate_normal_disagrees_with_hole_or_shaft')
    expected_area = 2*math.pi*radius*(hi-lo)
    if not close(sum(records[i]['area_mm2'] for i in ids), expected_area, max(1e-5, expected_area*1e-7)):
        issues.append('incomplete_or_intersected_cylinder_wall')
    end_edges = [[], []]
    for eid in sorted({e for i in ids for e in records[i]['edge_ids']}):
        edge = edges[eid]
        local_faces = set(edge['face_ids']) & set(ids)
        # 跳过柱面组内部的共享拼接边（被组内两张圆柱面共用）
        if len(local_faces) == 2:
            continue
        # 跳过整圆圆柱面的接缝边（seam edge，OCCT 中 IsClosed_s 为 True，对应 u=0 与 u=2π 接缝）
        if any(BRep_Tool.IsClosed_s(TopoDS.Edge_s(edge_shapes.FindKey(eid)), TopoDS.Face_s(faces.FindKey(i))) for i in local_faces):
            continue
        # 跳过零长度退化边
        if edge['degenerated']:
            continue
        if edge.get('curve_type') != 'Circle' or not close(edge.get('radius_mm', 0), radius):
            issues.append('non_circular_wall_boundary')
            continue
        end = min(range(2), key=lambda k: norm(sub(edge['center_mm'], ends[k])))
        if norm(sub(edge['center_mm'], ends[end])) > 1e-5:
            issues.append('wall_boundary_not_at_axial_end')
        end_edges[end].append(edge)
    end_states = []
    for k in range(2):
        if not close(sum(e['length_mm'] for e in end_edges[k]), 2*math.pi*radius, 1e-5):
            issues.append('end_ring_not_complete')
        outside_faces = {j for edge in end_edges[k] for j in edge['face_ids'] if j not in ids}
        if not outside_faces:
            end_states.append('unknown')
            continue
        states = set()
        for i in outside_faces:
            rec = records[i]
            if rec['surface_type'] != 'Plane' or abs(dot(rec['geometry']['surface_normal'], d)) < 1-1e-8:
                states.add('unknown')
                continue
            classification = BRepClass_FaceClassifier(TopoDS.Face_s(faces.FindKey(i)), gp_Pnt(*ends[k]), 1e-6).State()
            if classification == TopAbs_IN:
                states.add('closed')
                supports.add(i)
            elif classification == TopAbs_OUT:
                states.add('open')
            else:
                states.add('unknown')
        end_states.append(next(iter(states)) if len(states) == 1 else 'unknown')
    if 'unknown' in end_states:
        issues.append('end_condition_unresolved')
    if not is_hole:
        feature_type = 'cylindrical_shaft_segment'
    elif end_states == ['open', 'open']:
        feature_type = 'through_hole'
    elif sorted(end_states) == ['closed', 'open']:
        feature_type = 'flat_bottom_blind_hole'
    else:
        feature_type = 'cylindrical_hole_candidate'
        issues.append('not_a_simple_open_or_flat_bottom_hole')
    issues = sorted(set(issues))
    return {'type': feature_type if not issues else ('cylindrical_hole_candidate' if is_hole else 'shaft_candidate'),
            'status': 'validated_simple_geometry' if not issues else 'needs_review',
            'face_ids': ids, 'support_face_ids': sorted(supports),
            'geometry': {'diameter_mm': radius*2, 'axis_point_mm': p, 'axis_direction': d,
                         'axial_endpoints_mm': ends, 'axial_span_mm': hi-lo,
                         'depth_mm': hi-lo if is_hole and not issues else None,
                         'end_conditions': end_states},
            'issues': issues}


def obround_slot(ids, data, shape):
    """保守识别由两个平行半圆端壁与两块切向直壁组成的长圆通槽或平底长圆型腔。

    参数：
        ids: 来自槽腔候选面的连通面编号列表。
        data: 几何提取结果字典。
        shape: OCCT 单实体。
    返回：
        校验通过返回 `through_obround_slot` 或 `flat_bottom_obround_pocket` 特征字典，否则返回 None。
    """
    records = {f['id']: f for f in data['faces']}
    cylinders = [i for i in ids if records[i]['surface_type'] == 'Cylinder']
    planes = [i for i in ids if records[i]['surface_type'] == 'Plane']
    if len(planes) != 2 or len(cylinders) < 2 or len(planes)+len(cylinders) != len(ids):
        return None
    faces = mapped(shape, TopAbs_FACE)
    edge_shapes = mapped(shape, TopAbs_EDGE)
    edges = {e['id']: e for e in data['edges']}
    first = records[cylinders[0]]['geometry']
    radius = first['radius_mm']
    p, d = canonical_axis(first['axis_point_mm'], first['axis_direction'])
    centers = [p]
    ts = []
    for i in cylinders:
        g = records[i]['geometry']
        q, direction = canonical_axis(g['axis_point_mm'], g['axis_direction'])
        if not close(g['radius_mm'], radius) or norm(sub(d, direction)) > 1e-8:
            return None
        if faces.FindKey(i).Orientation().name != 'TopAbs_REVERSED':
            return None
        if not any(norm(sub(q, c)) < 1e-5 for c in centers):
            centers.append(q)
        ts.extend(dot(point, d) for point in g['axial_endpoints_mm'])
    if len(centers) != 2:
        return None
    lo, hi = min(ts), max(ts)
    span = hi-lo
    separation = norm(sub(centers[1], centers[0]))
    if span <= 1e-5 or separation <= 1e-5:
        return None
    center = [(a+b)/2 for a, b in zip(*centers)]
    long_dir = [v/separation for v in sub(centers[1], centers[0])]
    for i in planes:
        f = records[i]
        normal = f['geometry']['surface_normal']
        if abs(dot(normal, d)) > 1e-8 or abs(dot(normal, long_dir)) > 1e-8:
            return None
        if not all(close(abs(dot(sub(c, f['geometry']['point_mm']), normal)), radius) for c in centers):
            return None
        if not close(f['area_mm2'], separation*span, 1e-5):
            return None
        sign = -1 if faces.FindKey(i).Orientation().name == 'TopAbs_REVERSED' else 1
        if dot([v*sign for v in normal], sub(center, f['centroid_mm'])) <= 0:
            return None
    # Every curved end must cover one semicircle over the same axial interval.
    for c in centers:
        local = [i for i in cylinders if norm(sub(canonical_axis(records[i]['geometry']['axis_point_mm'], records[i]['geometry']['axis_direction'])[0], c)) < 1e-5]
        if not close(sum(records[i]['area_mm2'] for i in local), math.pi*radius*span, 1e-5):
            return None
    ends = [[center[j]+t*d[j] for j in range(3)] for t in (lo, hi)]
    perimeter = 2*math.pi*radius + 2*separation
    end_edges = [[], []]
    for eid in sorted({e for i in ids for e in records[i]['edge_ids']}):
        edge = edges[eid]
        local_faces = set(edge['face_ids']) & set(ids)
        if len(local_faces) == 2 or edge['degenerated']:
            continue
        if any(BRep_Tool.IsClosed_s(TopoDS.Edge_s(edge_shapes.FindKey(eid)), TopoDS.Face_s(faces.FindKey(i))) for i in local_faces):
            continue
        prop = GProp_GProps()
        BRepGProp.LinearProperties_s(edge_shapes.FindKey(eid), prop)
        t = dot(xyz(prop.CentreOfMass()), d)
        end = min(range(2), key=lambda k: abs(t-(lo,hi)[k]))
        if not close(t, (lo,hi)[end]):
            return None
        if edge.get('curve_type') == 'Circle':
            if not close(edge['radius_mm'], radius) or abs(abs(dot(edge['axis_direction'], d))-1) > 1e-8:
                return None
        elif edge.get('curve_type') != 'Line':
            return None
        end_edges[end].append(edge)
    states, supports = [], set()
    for k in range(2):
        if not close(sum(e['length_mm'] for e in end_edges[k]), perimeter, 1e-5):
            return None
        adjacent = {i for e in end_edges[k] for i in e['face_ids'] if i not in ids}
        for i in adjacent:
            rec = records[i]
            if rec['surface_type'] != 'Plane' or abs(dot(rec['geometry']['surface_normal'], d)) < 1-1e-8:
                return None
        if not adjacent:
            return None
        # 布尔建模常把平底拆成多块共面子面，直接用 FaceClassifier 测中心点可能落不到单块子面内；
        # 改用 3D 实体分类器沿轴线向端面外侧微偏 epsilon 探测材料内外（IN=封底，OUT=贯通开口）。
        # Boolean operations may split a planar floor into several faces.
        # Classify material just beyond the axial end instead of expecting
        # the center to lie inside every individual floor patch.
        epsilon = min(1e-4, span*1e-4, radius*1e-4)
        probe = [ends[k][j] + (-1 if k == 0 else 1)*epsilon*d[j] for j in range(3)]
        state = BRepClass3d_SolidClassifier(shape, gp_Pnt(*probe), 1e-7).State()
        if state == TopAbs_IN:
            states.append('closed'); supports.update(adjacent)
        elif state == TopAbs_OUT:
            states.append('open')
        else:
            return None
    if states != ['open','open'] and sorted(states) != ['closed','open']:
        return None
    return {'type': 'through_obround_slot' if states == ['open','open'] else 'flat_bottom_obround_pocket',
            'status': 'validated_simple_geometry', 'face_ids': ids, 'support_face_ids': sorted(supports),
            'issues': [], 'geometry': {'width_mm': 2*radius, 'overall_length_mm': separation+2*radius,
                                      'end_radius_mm': radius, 'straight_length_mm': separation,
                                      'axis_direction': d, 'length_direction': long_dir,
                                      'axial_endpoints_mm': ends, 'depth_mm': span, 'end_conditions': states}}


def group_features(data, shape, candidates):
    """将 Analysis Situs 四类候选面按孔、轴、槽腔、圆角顺序聚类、验证并建立初始 PMI 关联。

    说明：孔/轴优先消费同轴等径圆柱面，避免重复进入槽腔/圆角候选组；
    未通过保守几何验证的连通组均保留为 `needs_review`，不强行归类。
    """
    records = {f['id']: f for f in data['faces']}
    neighbors = {i: set(f['adjacent_face_ids']) for i, f in records.items()}
    features, assigned = [], set()

    def same_cylinder(a, b):
        ga, gb = records[a]['geometry'], records[b]['geometry']
        pa, da = canonical_axis(ga['axis_point_mm'], ga['axis_direction'])
        pb, db = canonical_axis(gb['axis_point_mm'], gb['axis_direction'])
        return close(ga['radius_mm'], gb['radius_mm']) and norm(sub(pa, pb)) < 1e-5 and norm(sub(da, db)) < 1e-8

    for command, is_hole in (('recognize-holes', True), ('recognize-shafts', False)):
        ids = {i for i in candidates.get(command, set()) if records[i]['surface_type'] == 'Cylinder'}
        for group in components(ids, neighbors, same_cylinder):
            feature = cylindrical_feature(group, data, shape, is_hole)
            feature['source_command'] = command
            features.append(feature)
            assigned.update(group)
    # A connected cavity/blend candidate is not automatically a pocket or fillet.
    for command, kind in (('recognize-cavities', 'cavity_candidate_group'), ('recognize-blends', 'blend_candidate_group')):
        for group in components(candidates.get(command, set())-assigned, neighbors):
            slot = obround_slot(group, data, shape) if command == 'recognize-cavities' and mapped(shape, TopAbs_SOLID).Extent() == 1 else None
            if slot is not None:
                slot['source_command'] = command
                features.append(slot)
                assigned.update(group)
                continue
            boxes = [records[i]['bbox_mm'] for i in group]
            low = [min(box['min'][j] for box in boxes) for j in range(3)]
            high = [max(box['max'][j] for box in boxes) for j in range(3)]
            features.append({'type': kind, 'status': 'needs_review', 'face_ids': group,
                             'support_face_ids': [], 'source_command': command,
                             'geometry': {'bbox_mm': {'min': low, 'max': high, 'size': sub(high, low)}},
                             'issues': ['connected_candidates_do_not_define_a_verified_machining_feature']})
    for i, feature in enumerate(features, 1):
        feature['id'] = f'F{i:04d}'
        feature['pmi_refs'] = []
        feature['design_tolerances'] = None
    for kind in ('dimensions', 'geometric_tolerances', 'datums'):
        for item in data['pmi'][kind]:
            item['feature_links'] = []
            for target in item['targets']:
                target_ids = set(target['face_ids'])
                for feature in features:
                    overlap = target_ids & set(feature['face_ids'] + feature['support_face_ids'])
                    if overlap:
                        item['feature_links'].append({'feature_id': feature['id'], 'role': target['role'],
                                                      'matched_face_ids': sorted(overlap),
                                                      'relation': 'source_PMI_target_overlap_not_inferred_applicability'})
                        feature['pmi_refs'].append({'kind': kind, 'label': item['label'], 'role': target['role']})
                        if kind == 'geometric_tolerances' or (kind == 'dimensions' and
                                (item['plus_minus'] is not None or item['limits'] is not None or item['has_class_of_tolerance'])):
                            if feature['design_tolerances'] is None:
                                feature['design_tolerances'] = []
                            feature['design_tolerances'].append({'kind': kind, 'label': item['label']})
    return features


def associate(data, shape, result_path, *, include_candidates=False):
    """特征关联主入口：串联跨内核面映射、保守特征聚类验证与 PMI 关联，返回 manufacturing 字典。

    参数：
        data: 几何提取结果字典（需满足 `data['shape_valid']` 为真）。
        shape: OCCT 实体。
        result_path: Analysis Situs 探针输出的 `result.json` 路径。
        include_candidates: 是否在返回字典中保留原始 `candidate_face_ids`（生产规则需要）。
    """
    if not data['shape_valid']:
        raise ValueError('Feature association requires valid geometry')
    sets, mapping = load_candidates(data, shape, result_path)
    features = group_features(data, shape, sets)
    covered = {i for f in features for i in f['face_ids']}
    ungrouped = {cmd: sorted(ids-covered) for cmd, ids in sets.items()}
    return {'status': 'partial_feature_coverage', 'face_mapping': mapping, 'features': features,
            **({'candidate_face_ids':{cmd:sorted(ids) for cmd,ids in sets.items()}} if include_candidates else {}),
            'candidate_faces_not_grouped': ungrouped,
            'unlinked_pmi_labels': [item['label'] for kind in ('dimensions','geometric_tolerances','datums')
                                   for item in data['pmi'][kind] if not item['feature_links']],
            'limitations': ['Verified classes are complete cylinders and two-ended obround slots/pockets with planar ends.',
                            'Counterbores, conical bottoms, intersecting holes and general slots/pockets may remain candidates.',
                            'PMI links preserve source target overlap; multi-target dimensions are not assigned as individual size tolerances.'],
            'summary': {'feature_records': len(features),
                        'validated_simple_features': sum(f['status'] == 'validated_simple_geometry' for f in features),
                        'needs_review': sum(f['status'] == 'needs_review' for f in features)}}
