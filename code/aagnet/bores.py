"""完整扩展孔系（多级阶梯孔、锪孔/沉头锥孔、相交贯穿孔网）发现与几何验证模块。

职责：
- 从纯几何与拓扑结构中识别超出简单单孔和两级沉孔范围的完整孔系特征：
  1. 多级通孔（multi_step_through_hole）、多级平底盲孔（multi_step_flat_bottom_blind_hole）、
     阶梯钻尖盲孔（stepped_drill_point_blind_hole）；
  2. 锥口锪通孔（countersunk_through_hole）、锥口锪盲孔（countersunk_blind_hole）；
  3. 相交贯穿孔网络（intersecting_hole_network）。
- 所有候选必须通过整孔端面条件、材料侧验证、名义空腔布尔无阻挡校验，以及相交孔的侧壁布尔差集面积闭环校验；
  凡存在不确定拓扑或归属重叠均保守弃权。

输入：
- data (dict): STEP 提取的几何与拓扑结构字典。
- shape (TopoDS_Shape): 单一有效的 OCCT 零件实体。
- cylinder_groups (list[list[int]]): 已通过内壁探针验证的同轴等径连通圆柱面组列表。
- excluded (iterable[int]): 已被前置规则占用的面 ID 集合。

输出：
- tuple[list[dict], dict]:
  - accepted: 无归属冲突且通过全部校验的扩展孔系特征列表；
  - summary: 接受统计、拒绝原因计数与歧义归属面 ID 列表。
"""
from collections import Counter
import math

from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeCone
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_FACE, TopAbs_IN
from OCP.gp import gp_Ax2, gp_Pnt, gp_Dir
from extract_step import mapped, xyz
from step_features import canonical_axis, close, components, dot, norm, sub, _open_end
from aagnet.compound import assert_void, describe_group, coaxial
from aagnet.edge_finishing import GeometryIndex

BORE_TYPES = {'multi_step_through_hole', 'multi_step_flat_bottom_blind_hole',
              'stepped_drill_point_blind_hole', 'countersunk_through_hole',
              'countersunk_blind_hole', 'intersecting_hole_network'}


def measure(shape, volume=False):
    """使用 OCCT GProp 计算给定拓扑形状的表面积或体积（取绝对值）。

    参数：
        shape (TopoDS_Shape): 待测量的 OCCT 形状（实体、壳或面）。
        volume (bool): 为 True 时测量体积（mm^3），为 False 时测量表面积（mm^2）。
    返回值：
        float: 测量得到的非负体积或面积数值。
    前置假设：
        shape 为有效的 OCCT 拓扑对象。
    """
    p = GProp_GProps()
    if volume:
        BRepGProp.VolumeProperties_s(shape, p)
    else:
        BRepGProp.SurfaceProperties_s(shape, p)
    return abs(p.Mass())


def point(g, t):
    """计算轴线参数坐标 t 对应的三维空间点坐标（axis_point + t * axis_direction）。

    参数：
        g (dict): 含 'axis_point' 与 'axis_direction' 的几何描述字典。
        t (float): 沿规范化轴向的投影参数（mm）。
    返回值：
        list[float]: 三维点坐标 [x, y, z]。
    前置假设：
        g['axis_direction'] 为单位向量，且 g['axis_point'] 位于轴线上并满足 dot(axis_point, axis_direction) == 0。
    """
    return [g['axis_point'][j] + t*g['axis_direction'][j] for j in range(3)]


def cylinder_tool(g):
    """根据圆柱段描述构造用于布尔空腔或相交裁剪校验的名义圆柱实体。

    参数：
        g (dict): 包含 axis_point、axis_direction、radius、lo、hi 的圆柱描述字典。
    返回值：
        TopoDS_Shape: 沿轴向从 lo 拉伸至 hi 的 OCCT 圆柱实体。
    前置假设：
        g['hi'] > g['lo'] 且 g['radius'] > 0。
    """
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*point(g, g['lo'])),
        gp_Dir(*g['axis_direction'])), g['radius'], g['hi']-g['lo']).Shape()


def cone_group(index, ids):
    """验证并聚合一组同轴圆锥面片为完整的圆台（锪口）或圆锥尖（钻尖）。

    OCCT 精度易踩坑点：
    - 从 STEP 导入的圆锥尖端投影回轴线时，常会残留 ~1e-15 mm 的极小非零半径；
    - OCCT 的 BRepPrimAPI_MakeCone 接受精确为 0.0 的尖端半径，但可能拒绝极小非零半径，因此需将 < 1e-9 mm 的残余半径归零。

    参数：
        index (GeometryIndex): 零件几何索引对象。
        ids (list[int]): 拓扑连通且几何键相同的圆锥面 ID 列表。
    返回值：
        dict: 包含 ids、axis_point、axis_direction、lo、hi、r0、r1 与全顶角 angle_deg 的圆锥描述字典。
    前置假设：
        ids 非空且均为 Cone 类型面；若面片参数不一致、材料侧校验失败或总面积不等于完整 360° 圆台侧面积，则抛出 ValueError。
    """
    first = index.surfaces[ids[0]].Cone()
    p, d = canonical_axis(xyz(first.Location()), xyz(first.Axis().Direction()))
    samples = []
    for i in ids:
        s = index.surfaces[i]; c = s.Cone()
        q, e = canonical_axis(xyz(c.Location()), xyz(c.Axis().Direction()))
        if (norm(sub(p, q)) > 1e-5 or norm(sub(d, e)) > 1e-8 or
                norm(sub(xyz(c.Apex()), xyz(first.Apex()))) > 1e-5 or
                not close(abs(c.SemiAngle()), abs(first.SemiAngle()))):
            raise ValueError('Cone patches disagree')
        index.material(i)
        u = (s.FirstUParameter()+s.LastUParameter())/2
        for v in (s.FirstVParameter(), s.LastVParameter()):
            q = xyz(s.Value(u, v)); t = dot(q, d)
            samples.append((t, norm(sub(q, point({'axis_point':p, 'axis_direction':d}, t)))))
    lo, hi = min(t for t, r in samples), max(t for t, r in samples)
    r0 = next(r for t, r in samples if close(t, lo))
    r1 = next(r for t, r in samples if close(t, hi))
    # 将 STEP 导出的圆锥顶点在轴向投影后产生的 ~1e-15 mm 浮点残差归零，避免后续 BRepPrimAPI_MakeCone 构体报错
    r0 = 0.0 if r0 < 1e-9 else r0
    r1 = 0.0 if r1 < 1e-9 else r1
    expected = math.pi*(r0+r1)*math.hypot(hi-lo, r1-r0)
    if hi-lo < 1e-5 or not close(sum(index.records[i]['area_mm2'] for i in ids), expected, max(1e-5, expected*1e-7)):
        raise ValueError('Cone is not a complete circular frustum or tip')
    return {'ids':ids, 'axis_point':p, 'axis_direction':d, 'lo':lo, 'hi':hi,
            'r0':r0, 'r1':r1, 'angle_deg':2*abs(first.SemiAngle())*180/math.pi}


def discover(data, shape, cylinder_groups, excluded=()):
    """发现并验证完整的同轴阶梯/锪口孔系以及相交贯穿孔网络。

    算法分两大阶段：
    1. 同轴阶梯/锪口孔链：
       - 以“独占环形台阶肩面”为边连接完整 360° 同轴圆柱段，仅接受无分叉的线性链（每个节点度数 <= 2）；
       - 逐端检验两个外露端口（钻尖圆锥、外扩锪口圆锥、独占平底圆盘或开放孔口），并对每段圆柱和圆锥执行布尔空腔校验；
       - 简单单孔和两级通沉孔故意跳过（continue），留给已冻结的简单孔/复合孔校验器处理。
    2. 相交贯穿孔网络：
       - 允许被交叉孔截断的同轴等径圆柱片重新合并；
       - 仅验证空腔体积不足以排除侧壁缺口（如开口槽），必须用 OCCT BRepAlgoAPI_Cut 将名义圆柱侧面减去其他相交孔工具体，
         并核对剩余理论侧面积与实际孔壁面片面积完全一致。

    参数：
        data (dict): STEP 提取的几何与拓扑结构字典。
        shape (TopoDS_Shape): 单一有效的 OCCT 零件实体。
        cylinder_groups (list[list[int]]): 已验证为内壁的同轴等径连通圆柱面组列表。
        excluded (iterable[int]): 需排除的已占用面 ID 集合。
    返回值：
        tuple[list[dict], dict]:
            - accepted: 无面归属重叠且通过校验的扩展孔系特征列表；
            - summary: 接受统计、拒绝原因计数与歧义归属面 ID 列表。
    前置假设：
        shape 为单一有效正体积实体，cylinder_groups 均已通过圆柱内侧探针验证。
    """
    index = GeometryIndex(data, shape); records = index.records
    excluded = set(excluded); rejected = Counter(); found = []
    groups = []
    for ids in cylinder_groups:
        if set(ids) & excluded:
            continue
        g = describe_group(ids, records)
        ts = [dot(q, g['axis_direction']) for i in ids for q in records[i]['geometry']['axial_endpoints_mm']]
        g.update(lo=min(ts), hi=max(ts)); groups.append(g)
    neighbors = index.neighbors
    cones = {i for i, f in records.items() if f['surface_type']=='Cone' and i not in excluded}
    conical = []
    for ids in components(cones, neighbors, lambda a,b:index.key(a)==index.key(b)):
        try:
            conical.append(cone_group(index, ids))
        except (ValueError, RuntimeError):
            rejected['incomplete_or_unsupported_cone'] += 1

    # 构建同轴阶梯图：仅当两完整同轴异径圆柱之间由唯一且独占的精确环形平面肩面连接时才建边
    links = {}; shoulders = {}
    for a, ga in enumerate(groups):
        links[a] = set()
        for b in range(a):
            gb = groups[b]
            if not (ga['complete'] and gb['complete'] and coaxial(ga, gb)) or close(ga['radius'], gb['radius']):
                continue
            joints = []
            for i in {j for k in ga['ids'] for j in neighbors[k]} & {j for k in gb['ids'] for j in neighbors[k]}:
                f = records[i]
                if f['surface_type']!='Plane' or i in excluded:
                    continue
                t = dot(f['geometry']['point_mm'], ga['axis_direction'])
                expected = math.pi*abs(ga['radius']**2-gb['radius']**2)
                # 严格核对肩面法向、轴向位置、环形面积、质心共轴以及邻接关系仅限于这两段圆柱（不与外部共享）
                if (abs(dot(f['geometry']['surface_normal'], ga['axis_direction'])) > 1-1e-8 and
                        close(max(ga['lo'], gb['lo']), min(ga['hi'], gb['hi'])) and
                        close(t, max(ga['lo'], gb['lo'])) and
                        close(f['area_mm2'], expected, max(1e-5, expected*1e-7)) and
                        norm(sub(f['centroid_mm'], point(ga, t))) < 1e-5 and
                        neighbors[i] == set(ga['ids']+gb['ids'])):
                    joints.append(i)
            if len(joints)==1:
                links[a].add(b); links[b].add(a); shoulders[frozenset((a,b))] = joints[0]

    for chain in components(set(range(len(groups))), links):
        gs = [groups[k] for k in chain]
        # 阶梯孔必须是无分支的完整圆柱链（任意节点至多连接前后两段）
        if not all(g['complete'] for g in gs) or any(len(links[k])>2 for k in chain):
            continue
        owned = {i for g in gs for i in g['ids']}
        floors = [v for pair,v in shoulders.items() if pair.issubset(chain)]
        owned.update(floors); used_cones = []; ends = []; caps = []
        try:
            for k in chain:
                g = groups[k]
                for t in (g['lo'], g['hi']):
                    # 若当前端点已通过环形肩面接到链内下一段圆柱，则不是外部端口
                    if any(close(dot(records[shoulders[frozenset((k,j))]]['geometry']['point_mm'],g['axis_direction']),t) for j in links[k]):
                        continue
                    attached = [c for c in conical if coaxial(g,c) and
                        any(neighbors[i] & set(c['ids']) for i in g['ids']) and
                        ((close(c['lo'],t) and close(c['r0'],g['radius'])) or
                         (close(c['hi'],t) and close(c['r1'],g['radius'])))]
                    if attached:
                        if len(attached)!=1:
                            raise ValueError('Ambiguous conical endpoint')
                        c = attached[0]; far, rfar = (c['hi'],c['r1']) if close(c['lo'],t) else (c['lo'],c['r0'])
                        if min(c['lo'],c['hi']) < g['hi']-1e-5 and max(c['lo'],c['hi']) > g['lo']+1e-5:
                            raise ValueError('Cone overlaps axial cylinder range')
                        if rfar < 1e-5:
                            # 钻尖端：外端半径收敛为 0，且尖端外侧微小偏移点必须位于实体材料内部（确保封闭）
                            if any(neighbors[i]-set(g['ids']+c['ids']) for i in c['ids']):
                                raise ValueError('Tip has additional connections')
                            probe = point(g, far+(1 if far>t else -1)*1e-4)
                            if BRepClass3d_SolidClassifier(shape,gp_Pnt(*probe),1e-7).State()!=TopAbs_IN:
                                raise ValueError('Tip not closed by material')
                            end = 'drill_point'
                        else:
                            # 锥口锪端：外端半径必须严格大于圆柱半径，且大口端通过开放孔口检验
                            if rfar <= g['radius']+1e-5:
                                raise ValueError('Mouth cone must widen outwards')
                            _open_end(data,shape,c['ids'],point(g,far),rfar,g['axis_direction'])
                            if any(neighbors[i]-set(g['ids']+c['ids'])-
                                   {j for j,f in records.items() if f['surface_type']=='Plane'} for i in c['ids']):
                                raise ValueError('Cone has unsupported side connections')
                            end = 'countersunk_open'
                        used_cones.append(c); owned.update(c['ids'])
                        ends.append({'kind':end,'center_mm':point(g,far),'radius_mm':rfar,'cone':c})
                        continue
                    # 平底盖面必须是仅与当前孔壁邻接的完整圆盘，绝不能把共享的外部毛坯面误当作孔底
                    disks = [j for i in g['ids'] for j in neighbors[i] if records[j]['surface_type']=='Plane' and
                        close(dot(records[j]['geometry']['point_mm'],g['axis_direction']),t) and
                        abs(dot(records[j]['geometry']['surface_normal'],g['axis_direction']))>1-1e-8 and
                        close(records[j]['area_mm2'],math.pi*g['radius']**2) and neighbors[j]==set(g['ids']) and
                        norm(sub(records[j]['centroid_mm'],point(g,t)))<1e-5]
                    if disks:
                        if len(set(disks))!=1:
                            raise ValueError('Ambiguous cap')
                        cap = disks[0]; index.material(cap); owned.add(cap); caps.append(cap)
                        ends.append({'kind':'flat_bottom','center_mm':point(g,t),'radius_mm':g['radius']})
                    else:
                        _open_end(data,shape,g['ids'],point(g,t),g['radius'],g['axis_direction'])
                        ends.append({'kind':'open','center_mm':point(g,t),'radius_mm':g['radius']})
            if len(ends)!=2 or not any(e['kind'] in ('open','countersunk_open') for e in ends):
                raise ValueError('Assembly must have two endpoints and a verified mouth')
            types = {e['kind'] for e in ends}
            if len(gs)>1 and 'drill_point' in types:
                kind = 'stepped_drill_point_blind_hole'
            elif 'countersunk_open' in types:
                kind = 'countersunk_blind_hole' if types & {'flat_bottom','drill_point'} else 'countersunk_through_hole'
            elif len(gs)>1 and 'flat_bottom' in types:
                kind = 'multi_step_flat_bottom_blind_hole'
            elif len(gs)>2 and types=={'open'}:
                kind = 'multi_step_through_hole'
            else:
                continue # 简单单孔和两级通沉孔交由已冻结的现有校验器处理，不在此重复认领
            for g in gs:
                assert_void(shape,cylinder_tool(g),math.pi*g['radius']**2*(g['hi']-g['lo']))
                for i in g['ids']:
                    index.material(i)
            for c in used_cones:
                tool = BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(*point(c,c['lo'])),gp_Dir(*c['axis_direction'])),
                    c['r0'],c['r1'],c['hi']-c['lo']).Shape()
                assert_void(shape,tool,math.pi*(c['hi']-c['lo'])*(c['r0']**2+c['r1']**2+c['r0']*c['r1'])/3)
            depths = [dot(e['center_mm'],gs[0]['axis_direction']) for e in ends]
            dimensions = {'axis_point_mm':gs[0]['axis_point'],'axis_direction':gs[0]['axis_direction'],
                'segments':[{'diameter_mm':2*g['radius'],'length_mm':g['hi']-g['lo'],
                             'axial_range_mm':[g['lo'],g['hi']],'face_ids':g['ids']} for g in sorted(gs,key=lambda x:x['lo'])],
                'ends':[{k:v for k,v in e.items() if k!='cone'} for e in ends],
                'cones':[{'face_ids':c['ids'],'diameters_mm':[2*c['r0'],2*c['r1']],
                          'axial_length_mm':c['hi']-c['lo'],'included_angle_deg':c['angle_deg']} for c in used_cones],
                'total_axial_depth_mm':abs(depths[1]-depths[0]),'dimensions_source':'computed_from_geometry',
                'semantic_scope':'Nominal bore geometry only; countersink fastener purpose versus edge-breaking intent, machining history and design tolerances are not inferred.'}
            found.append({'type':kind,'face_ids':sorted(owned),'context_face_ids':[], 'geometry':dimensions,
                'component_roles':{'cylindrical_walls':sorted(i for g in gs for i in g['ids']),
                                   'shoulders':sorted(floors),'conical_faces':sorted(i for c in used_cones for i in c['ids']),
                                   'flat_bottom':caps}})
        except (ValueError, RuntimeError) as error:
            rejected[str(error)] += 1

    # 第二阶段：相交贯穿孔网络识别。
    # 每根被相交截断的孔壁，其真实面积必须精确等于“完整名义圆柱侧面减去其他相交孔工具体”的布尔差集面积；
    # 仅做空腔体积无阻挡校验不够，否则容易把侧边开口槽误判为相交孔。
    taken = excluded | {i for f in found for i in f['face_ids']}
    candidates = []
    for g in groups:
        if set(g['ids']) & taken:continue
        match=next((c for c in candidates if coaxial(c,g) and close(c['radius'],g['radius'])),None)
        if match is None:
            candidates.append(dict(g,ids=list(g['ids'])))
        else:
            # 交叉孔可能把同一根贯穿孔的圆柱壁劈成拓扑上不连通的多段；
            # 仅在此处允许按同轴等径重新拼合，下方必须由完整空腔与布尔差集侧面积闭环解释每一处缺口。
            match['ids'].extend(g['ids']);match['lo']=min(match['lo'],g['lo']);match['hi']=max(match['hi'],g['hi'])
    crossing = {k:set() for k in range(len(candidates))}
    for a, ga in enumerate(candidates):
        for b in range(a):
            gb = candidates[b]
            if abs(dot(ga['axis_direction'],gb['axis_direction']))>1-1e-8:
                continue
            if not any(neighbors[i] & set(gb['ids']) for i in ga['ids']):
                continue
            common = BRepAlgoAPI_Common(cylinder_tool(ga),cylinder_tool(gb))
            if common.IsDone() and measure(common.Shape(),True)>1e-6:
                crossing[a].add(b); crossing[b].add(a)
    for network in components(set(crossing),crossing):
        if len(network)<2:
            continue
        gs = [candidates[k] for k in network]; tools = [cylinder_tool(g) for g in gs]
        try:
            openings=[]
            for k,g in enumerate(gs):
                assert_void(shape,tools[k],math.pi*g['radius']**2*(g['hi']-g['lo']))
                # 当前首版相交孔规则要求网络中的每条分支均为两端贯通的通孔，盲孔分支保留复核
                for t in (g['lo'],g['hi']):
                    _open_end(data,shape,g['ids'],point(g,t),g['radius'],g['axis_direction'])
                openings.append([point(g,g['lo']),point(g,g['hi'])])
                # 取出名义圆柱的侧面，依次布尔减去同网络中所有其他相交孔实体，得到理论残余侧壁面积
                lateral = next(f for f in _faces(tools[k]) if _is_cylinder(f))
                expected=lateral
                for j,tool in enumerate(tools):
                    if j==k:continue
                    cut=BRepAlgoAPI_Cut(expected,tool)
                    if not cut.IsDone():raise ValueError('Crossing wall subtraction failed')
                    expected=cut.Shape()
                area=sum(records[i]['area_mm2'] for i in g['ids'])
                if not close(measure(expected),area,max(1e-5,area*2e-6)):
                    raise ValueError('Incomplete wall not explained exclusively by intersecting bores')
                for i in g['ids']:index.material(i)
            ids=sorted(i for g in gs for i in g['ids'])
            found.append({'type':'intersecting_hole_network','face_ids':ids,'context_face_ids':[],
                'geometry':{'bores':[{'axis_point_mm':g['axis_point'],'axis_direction':g['axis_direction'],
                    'diameter_mm':2*g['radius'],'axial_span_mm':g['hi']-g['lo'], 'face_ids':g['ids'],
                    'mouth_centers_mm':openings[k]} for k,g in enumerate(gs)],
                    'dimensions_source':'computed_from_geometry','scope':'Intersecting full through bores; blind branches remain reviewable.'},
                'component_roles':{f'bore_{k+1}_wall':g['ids'] for k,g in enumerate(gs)}})
        except (ValueError,RuntimeError) as error:
            rejected[str(error)]+=1
    # 若任一面同时被多个候选特征认领，则相关候选全部保守弃权
    counts=Counter(i for c in found for i in c['face_ids'])
    ambiguous={i for i,n in counts.items() if n>1}
    accepted=[c for c in found if not set(c['face_ids']) & ambiguous]
    return accepted, {'accepted_counts':dict(Counter(c['type'] for c in accepted)),
        'rejected_reason_counts':dict(rejected),'reference_labels_used':False,
        'ambiguous_owned_face_ids':sorted(ambiguous)}


def _faces(shape):
    """提取 OCCT 形状中包含的所有 TopoDS_Face 列表。

    参数：
        shape (TopoDS_Shape): OCCT 拓扑形状。
    返回值：
        list[TopoDS_Face]: 形状内的全部面对象列表。
    前置假设：
        shape 为有效的 OCCT 拓扑对象。
    """
    from OCP.TopoDS import TopoDS
    fm=mapped(shape,TopAbs_FACE)
    return [TopoDS.Face_s(fm.FindKey(i)) for i in range(1,fm.Extent()+1)]


def _is_cylinder(face):
    """判断单个 OCCT 面是否为解析圆柱面（GeomAbs_Cylinder）。

    参数：
        face (TopoDS_Face): 待检查的 OCCT 面。
    返回值：
        bool: 曲面类型为 GeomAbs_Cylinder 时返回 True。
    前置假设：
        face 为有效的 TopoDS_Face。
    """
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    return BRepAdaptor_Surface(face).GetType().name=='GeomAbs_Cylinder'
