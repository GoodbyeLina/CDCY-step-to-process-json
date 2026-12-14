"""保守直壁棱柱型腔、阶梯（台阶）与矩形通槽发现模块。

职责：
- 从纯几何与拓扑结构中识别由直平面构成的棱柱加工单元：
  1. 有底腔/台阶：rectangular_pocket、open_rectangular_step、prismatic_pocket、open_prismatic_step；
  2. 多单元共向组合腔：complex_prismatic_cavity；
  3. 贯穿矩形槽：rectangular_through_slot（含四壁封闭通槽与两壁/三壁开放端通槽）。
- 对每个候选单元执行精确的裁剪底面有限拉伸布尔空腔校验（BRepPrimAPI_MakePrism + assert_void），
  绝不仅凭包围盒推断空腔；凡带倒角、圆角、斜面或交互干涉侧壁的复杂腔体均保守弃权。

输入：
- data (dict): STEP 提取的几何与拓扑结构字典。
- shape (TopoDS_Shape): 单一有效的 OCCT 零件实体。
- excluded (iterable[int]): 已被前置规则占用的面 ID 集合。

输出：
- tuple[list[dict], dict]:
  - accepted: 无面归属冲突且通过全部几何与空腔校验的棱柱特征列表；
  - summary: 接受统计、按平面组记录的拒绝原因及歧义归属面 ID 列表。
"""
from collections import Counter
from itertools import combinations

from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeFace
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.TopAbs import TopAbs_IN, TopAbs_OUT
from OCP.gp import gp_Pnt, gp_Vec
from step_features import close, components, dot, norm, sub
from aagnet.compound import assert_void
from aagnet.edge_finishing import GeometryIndex, cross, unit

PRISMATIC_TYPES = {'rectangular_pocket','rectangular_through_slot',
                   'open_rectangular_step','prismatic_pocket','open_prismatic_step',
                   'complex_prismatic_cavity'}


def normal(index, i):
    """获取平面 i 考虑拓扑朝向后的外法向单位向量（指向空气/空腔侧）。

    参数：
        index (GeometryIndex): 零件几何索引对象。
        i (int): 平面几何面 ID。
    返回值：
        list[float]: 指向实体外部的单位法向量。
    前置假设：
        i 对应的面为 Plane 类型。
    """
    n = index.records[i]['geometry']['surface_normal']
    return [-v for v in n] if index.records[i]['orientation']=='TopAbs_REVERSED' else n


def vertices(index, ids):
    """收集一组面所有关联边上的采样点列表，用于计算沿指定方向的投影范围。

    参数：
        index (GeometryIndex): 零件几何索引对象。
        ids (iterable[int]): 面 ID 集合。
    返回值：
        list[list[float]]: 所有边采样点坐标列表。
    前置假设：
        ids 中的面均存在于 index.records 中。
    """
    return [q for i in ids for e in index.records[i]['edge_ids'] for q in index.points(e)]


def extent(points, direction):
    """计算点集沿单位方向 direction 的最小与最大投影坐标。

    参数：
        points (list[list[float]]): 三维点坐标列表。
        direction (list[float]): 单位方向向量。
    返回值：
        tuple[float, float]: (最小投影值, 最大投影值)。
    前置假设：
        points 非空，direction 为单位向量。
    """
    ts = [dot(p,direction) for p in points]
    return min(ts), max(ts)


def rectangle(index, ids, n):
    """检验一组共面平面面片的外边界是否构成严格矩形，并返回其长宽与面内正交基轴。

    参数：
        index (GeometryIndex): 零件几何索引对象。
        ids (list[int]): 共面平面面 ID 列表。
        n (list[float]): 该平面的单位法向量。
    返回值：
        dict | None: 若外边界全为直线、面积等于 (x1-x0)*(y1-y0) 且每条边界边都贴合四条矩形边之一，
                     返回包含 length_mm、width_mm、in_plane_axes、projected_ranges_mm 的字典；否则返回 None。
    前置假设：
        ids 中的面共面且法向为 n。
    """
    boundary=index.boundary(ids)
    if not boundary or any(index.edges[e].get('curve_type')!='Line' for e,j in boundary):
        return None
    points=[q for e,j in boundary for q in index.points(e)]
    first=index.points(boundary[0][0]); u=unit(sub(first[-1],first[0])); v=unit(cross(n,u))
    x0,x1=extent(points,u);y0,y1=extent(points,v)
    if min(x1-x0,y1-y0)<1e-5:
        return None
    if not close(sum(index.records[i]['area_mm2'] for i in ids),(x1-x0)*(y1-y0)):
        return None
    for e,j in boundary:
        qs=index.points(e)
        if not any(all(close(dot(q,d),t) for q in qs) for d,t in ((u,x0),(u,x1),(v,y0),(v,y1))):
            return None
    return {'length_mm':max(x1-x0,y1-y0),'width_mm':min(x1-x0,y1-y0),
            'in_plane_axes':[u,v],'projected_ranges_mm':[[x0,x1],[y0,y1]]}


def floor_cell(index, ids, plane_owner, excluded):
    """以平面组 ids 作为候选底面，验证其是否构成单深度直壁棱柱型腔或开放阶梯单元。

    OCCT 几何校验要点：
    - 区分“向上升起的腔壁（lo == base 且 hi > base）”与“向下延伸的开放边侧壁（lo < base）”：
      对于开放边，毛坯外侧壁可能在零件其他部位高于底面，因此只在当前开放边中段上方做内外两侧实体探针，
      确认该边正上方无材料阻挡即可；
    - 校验空腔时，直接用 BRepPrimAPI_MakePrism 沿外法向 n 拉伸精确的裁剪底面 TopoDS_Face（天然保留底面内的岛屿/孔洞），
      绝不用外接矩形包围盒替代，避免底面存在岛屿凸台时误判。

    参数：
        index (GeometryIndex): 零件几何索引对象。
        ids (list[int]): 作为候选底面的共面平面组 ID 列表。
        plane_owner (dict[int, list[int]]): 面 ID 到其所属共面平面组的映射。
        excluded (set[int]): 已被前置特征占用的面 ID 集合。
    返回值：
        dict: 校验通过的型腔或阶梯特征字典。
    前置假设：
        ids 非空且均为同一共面平面组；若边界存在曲线、斜壁、不等高侧壁、非平面口部或空腔内有材料阻挡，则抛出 ValueError。
    """
    n=normal(index,ids[0]); base=dot(index.records[ids[0]]['geometry']['point_mm'],n)
    boundary=index.boundary(ids)
    if any(index.edges[e].get('curve_type')!='Line' for e,j in boundary):
        raise ValueError('Floor has curved boundaries or intersecting features')
    walls={}; openings=[]; context=set()
    for e,j in boundary:
        if index.records[j]['surface_type']!='Plane' or abs(dot(normal(index,j),n))>1e-8:
            raise ValueError('Floor boundary lacks perpendicular planar support')
        group=plane_owner[j]
        lo,hi=extent(vertices(index,group),n)
        if close(lo,base) and hi>base+1e-5:
            key=tuple(group); walls.setdefault(key,[]).append(e)
        elif lo<base-1e-5 and hi>=base-1e-5:
            # 毛坯外侧壁可能在零件别处高于当前底面，因此只检查当前开放底边中段正上方的内外微小偏移点是否均为空腔
            for q in index.points(e)[1:-1]:
                inside=[q[k]+1e-4*n[k]-1e-4*normal(index,j)[k] for k in range(3)]
                outside=[q[k]+1e-4*n[k]+1e-4*normal(index,j)[k] for k in range(3)]
                if any(BRepClass3d_SolidClassifier(index.shape,gp_Pnt(*p),1e-7).State()!=TopAbs_OUT
                       for p in (inside,outside)):
                    raise ValueError('Open floor edge has obstructed space above it')
            openings.append(e); context.update(group)
        else:
            raise ValueError('Wall has mixed or unsupported axial levels')
    if not walls:
        raise ValueError('No rising cavity wall')
    depth=None; owned=set(ids); rim=set()
    for group,rails in walls.items():
        if set(group)&excluded:
            raise ValueError('Cavity wall already belongs to another verified feature')
        lo,hi=extent(vertices(index,group),n); height=hi-base
        if depth is not None and not close(depth,height):
            raise ValueError('Unequal wall heights require explicit multilevel composition')
        depth=height
        # 侧壁总面积必须严格等于“底边导轨长度和 × 腔深”，防止侧壁被中途开孔或与外部大平面共用
        expected=sum(index.edges[e]['length_mm'] for e in rails)*height
        if not close(sum(index.records[i]['area_mm2'] for i in group),expected,max(1e-5,expected*1e-7)):
            raise ValueError('Wall is interrupted, shared or not the whole extruded floor edge')
        for i in group:index.material(i)
        for e,j in index.boundary(group):
            qs=index.points(e); ts=[dot(q,n) for q in qs]
            if all(close(t,hi) for t in ts):
                if index.records[j]['surface_type']!='Plane' or dot(normal(index,j),n)<1-1e-8:
                    raise ValueError('Wall rim is not an outward planar mouth')
                rim.add(j)
            elif all(close(t,base) for t in ts):
                if j not in ids:
                    raise ValueError('Wall floor has additional connections')
            elif j not in {k for g in walls for k in g}:
                # 开放阶梯的侧壁端部允许接到向下延伸的外部毛坯侧壁，但该侧壁必须垂直于底面且延伸到底面以下
                if (index.records[j]['surface_type']!='Plane' or
                        abs(dot(normal(index,j),n))>1e-8 or
                        extent(vertices(index,[j]),n)[0]>base+1e-5):
                    raise ValueError('Wall has unsupported side connection')
                context.add(j)
        owned.update(group)
    # 直接拉伸精确的裁剪底面 TopoDS_Face（自动避开底面岛屿/孔洞）进行布尔空腔校验，绝不使用包围盒近似
    for i in ids:
        index.material(i)
        sweep=BRepPrimAPI_MakePrism(index.faces[i],gp_Vec(*[depth*x for x in n])).Shape()
        assert_void(index.shape,sweep,index.records[i]['area_mm2']*depth)
    rect=rectangle(index,ids,n)
    kind=('open_rectangular_step' if openings else 'rectangular_pocket') if rect else (
          'open_prismatic_step' if openings else 'prismatic_pocket')
    return {'type':kind,'face_ids':sorted(owned),'context_face_ids':sorted((rim|context)-owned),
        'component_roles':{'floor':ids,'walls':sorted(owned-set(ids))},
        'geometry':{'opening_direction':n,'floor_level_mm':base,'depth_mm':depth,
                    'floor_area_mm2':sum(index.records[i]['area_mm2'] for i in ids),
                    'nominal_void_volume_mm3':sum(index.records[i]['area_mm2'] for i in ids)*depth,
                    'open_boundary_edge_ids':sorted(openings),'rectangular_dimensions':rect,
                    'dimensions_source':'computed_from_geometry',
                    'scope':'Exact straight planar-wall cell; not machining history or stock selection.'}}


def through_rectangles(index, plane_groups, excluded):
    """识别由四面朝内矩形壁和两端完整平面开口构成的封闭矩形通槽（rectangular_through_slot）。

    参数：
        index (GeometryIndex): 零件几何索引对象。
        plane_groups (list[list[int]]): 共面连通平面组列表。
        excluded (set[int]): 已被占用的面 ID 集合。
    返回值：
        list[dict]: 通过四壁面积、两端开口探测与棱柱布尔空腔校验的封闭矩形通槽列表。
    前置假设：
        不假设通槽轴线平行于世界 Z 轴，而是由相邻正交平面的实际公共棱线方向生成候选轴向。
    """
    usable=[g for g in plane_groups if not set(g)&excluded]; found=[]
    # 候选贯通方向由实际相邻正交平面的公共直线方向（叉积）生成，兼容任意姿态零件
    hypotheses=set()
    for group in usable:
        for e,j in index.boundary(group):
            if index.edges[e].get('curve_type')!='Line' or index.records[j]['surface_type']!='Plane':continue
            a=normal(index,group[0]);b=normal(index,j)
            if abs(dot(a,b))>1e-8:continue
            n=unit(cross(a,b)); _,n=_canonical(n)
            hypotheses.add(tuple(round(v,9) for v in n))
    for n in sorted(hypotheses):
        walls=[g for g in usable if abs(dot(normal(index,g[0]),n))<1e-8]
        owner={i:k for k,g in enumerate(walls) for i in g}
        graph={k:{owner[j] for i in g for j in index.neighbors[i] if j in owner and owner[j]!=k}
               for k,g in enumerate(walls)}
        for cycle in components(set(graph),graph):
            if len(cycle)!=4 or any(len(graph[k])!=2 for k in cycle):continue
            gs=[walls[k] for k in cycle]; ns=[normal(index,g[0]) for g in gs]
            # 必须恰好由两对法向相反且互相正交的平面组成，并且法向指向槽腔内部（排除凸起的外方柱）
            pairs=[(a,b) for a,b in combinations(range(4),2) if dot(ns[a],ns[b])<-1+1e-8]
            if len(pairs)!=2 or len({i for p in pairs for i in p})!=4:continue
            a,b=pairs[0];c,d=pairs[1]; u=ns[a];v=ns[c]
            if abs(dot(u,v))>1e-8:continue
            x0=dot(index.records[gs[a][0]]['geometry']['point_mm'],u)
            x1=dot(index.records[gs[b][0]]['geometry']['point_mm'],u)
            y0=dot(index.records[gs[c][0]]['geometry']['point_mm'],v)
            y1=dot(index.records[gs[d][0]]['geometry']['point_mm'],v)
            if min(x1-x0,y1-y0)<1e-5:continue # 外凸方柱的相对法向朝外，x1-x0 或 y1-y0 为负，在此被直接剔除
            ranges=[extent(vertices(index,g),n) for g in gs];lo,hi=ranges[0]
            if hi-lo<1e-5 or any(not close(x,lo) or not close(y,hi) for x,y in ranges):continue
            ids={i for g in gs for i in g};rim=set()
            try:
                for k,g in enumerate(gs):
                    expected=(y1-y0 if k in (a,b) else x1-x0)*(hi-lo)
                    if not close(sum(index.records[i]['area_mm2'] for i in g),expected):
                        raise ValueError('Through slot wall is not complete')
                    for i in g:index.material(i)
                for e,j in index.boundary(ids):
                    ts=[dot(q,n) for q in index.points(e)]
                    if not (all(close(t,lo) for t in ts) or all(close(t,hi) for t in ts)):
                        raise ValueError('Through slot has an unexpected boundary')
                    if index.records[j]['surface_type']!='Plane' or abs(dot(normal(index,j),n))<1-1e-8:
                        raise ValueError('Through slot rim is not planar')
                    rim.add(j)
                def p(x,y,z):return [x*u[j]+y*v[j]+z*n[j] for j in range(3)]
                # 验证两端孔口中心既不被端面封盖（FaceClassifier == OUT），且端面外侧微小偏移点处于空气中（SolidClassifier == OUT）
                for z in (lo,hi):
                    center=p((x0+x1)/2,(y0+y1)/2,z)
                    for j in rim:
                        if close(dot(index.records[j]['geometry']['point_mm'],n),z) and BRepClass_FaceClassifier(
                                index.faces[j],gp_Pnt(*center),1e-7).State()!=TopAbs_OUT:
                            raise ValueError('Through slot is capped')
                    outside=p((x0+x1)/2,(y0+y1)/2,z+(-1e-4 if z==lo else 1e-4))
                    if BRepClass3d_SolidClassifier(index.shape,gp_Pnt(*outside),1e-7).State()!=TopAbs_OUT:
                        raise ValueError('Through opening blocked beyond rim')
                poly=BRepBuilderAPI_MakePolygon()
                for x,y in ((x0,y0),(x1,y0),(x1,y1),(x0,y1)):poly.Add(gp_Pnt(*p(x,y,lo)))
                poly.Close(); face=BRepBuilderAPI_MakeFace(poly.Wire()).Face()
                tool=BRepPrimAPI_MakePrism(face,gp_Vec(*[(hi-lo)*x for x in n])).Shape()
                assert_void(index.shape,tool,(x1-x0)*(y1-y0)*(hi-lo))
                found.append({'type':'rectangular_through_slot','face_ids':sorted(ids),'context_face_ids':sorted(rim),
                    'component_roles':{'walls':sorted(ids)},'geometry':{'axis_direction':list(n),
                        'length_mm':max(x1-x0,y1-y0),'width_mm':min(x1-x0,y1-y0),'through_depth_mm':hi-lo,
                        'dimensions_source':'computed_from_geometry'}})
            except (ValueError,RuntimeError):continue
    return found


def _canonical(n):
    """对方向向量调用 canonical_axis 做符号规范化，消除 +n 与 -n 的重复假设。

    参数：
        n (list[float]): 单位方向向量。
    返回值：
        tuple[list[float], list[float]]: (原点投影点, 规范化方向向量)。
    前置假设：
        n 为非零三维向量。
    """
    from step_features import canonical_axis
    return canonical_axis([0,0,0],n)


def open_through_slots(index, plane_groups, excluded):
    """识别由一对相对完整矩形侧壁（及 0 或 1 个封闭端壁）构成、深度方向两端贯通的开放矩形通槽。

    参数：
        index (GeometryIndex): 零件几何索引对象。
        plane_groups (list[list[int]]): 共面连通平面组列表。
        excluded (set[int]): 已被占用的面 ID 集合。
    返回值：
        list[dict]: 通过端面开口检验与布尔空腔校验的开放矩形通槽列表（若两端均封闭则跳过，留给 through_rectangles）。
    前置假设：
        相对两壁均为严格矩形且在槽长与贯通深度上的投影范围完全重合。
    """
    found=[];usable=[g for g in plane_groups if not set(g)&excluded]
    owner={i:g for g in plane_groups for i in g}
    for ga,gb in combinations(usable,2):
        w=normal(index,ga[0])
        if dot(w,normal(index,gb[0]))>-1+1e-8:continue
        y0=dot(index.records[ga[0]]['geometry']['point_mm'],w)
        y1=dot(index.records[gb[0]]['geometry']['point_mm'],w)
        if y1-y0<1e-5:continue
        rect=rectangle(index,ga,w)
        if rect is None or rectangle(index,gb,w) is None:continue
        for n in rect['in_plane_axes']:
            u=unit(cross(w,n))
            x0,x1=extent(vertices(index,ga),u);lo,hi=extent(vertices(index,ga),n)
            bx0,bx1=extent(vertices(index,gb),u);blo,bhi=extent(vertices(index,gb),n)
            if not all(close(a,b) for a,b in ((x0,bx0),(x1,bx1),(lo,blo),(hi,bhi))):continue
            ids=set(ga+gb);rim=set();end_walls=set()
            try:
                for group in (ga,gb):
                    for e,j in index.boundary(group):
                        qs=index.points(e)
                        if index.records[j]['surface_type']!='Plane':
                            raise ValueError('Open through slot has curved rim')
                        if all(close(dot(q,n),lo) for q in qs) or all(close(dot(q,n),hi) for q in qs):
                            if abs(dot(normal(index,j),n))<1-1e-8:
                                raise ValueError('Depth rim is not planar and perpendicular')
                            rim.add(j)
                        elif all(close(dot(q,u),x0) for q in qs) or all(close(dot(q,u),x1) for q in qs):
                            if abs(dot(normal(index,j),u))<1-1e-8:
                                raise ValueError('Slot end is not perpendicular')
                            rim.add(j)
                        else:raise ValueError('Open through slot has interrupted wall')
                def p(x,y,z):return [x*u[k]+y*w[k]+z*n[k] for k in range(3)]
                for z in (lo,hi):
                    center=p((x0+x1)/2,(y0+y1)/2,z)
                    if any(BRepClass_FaceClassifier(index.faces[j],gp_Pnt(*center),1e-7).State()!=TopAbs_OUT
                           for j in rim if abs(dot(normal(index,j),n))>1-1e-8):
                        raise ValueError('Through slot has a floor or cap')
                    q=p((x0+x1)/2,(y0+y1)/2,z+(-1e-4 if z==lo else 1e-4))
                    if BRepClass3d_SolidClassifier(index.shape,gp_Pnt(*q),1e-7).State()!=TopAbs_OUT:
                        raise ValueError('Through slot rim is blocked')
                closed_ends=0
                for x in (x0,x1):
                    center=p(x,(y0+y1)/2,(lo+hi)/2)
                    caps=[j for j in rim if abs(dot(normal(index,j),u))>1-1e-8 and
                          close(dot(index.records[j]['geometry']['point_mm'],u),x) and
                          BRepClass_FaceClassifier(index.faces[j],gp_Pnt(*center),1e-7).State()==TopAbs_IN]
                    if caps:
                        capids={i for j in caps for i in owner[j]}
                        if capids & excluded or not close(sum(index.records[i]['area_mm2'] for i in capids),(y1-y0)*(hi-lo)):
                            raise ValueError('Slot end wall shared or incomplete')
                        end_walls.update(capids);closed_ends+=1
                if closed_ends==2:continue # 四壁封闭矩形通槽已由 through_rectangles 单独处理，避免重复认领
                ids.update(end_walls)
                for i in ids:index.material(i)
                poly=BRepBuilderAPI_MakePolygon()
                for x,y in ((x0,y0),(x1,y0),(x1,y1),(x0,y1)):poly.Add(gp_Pnt(*p(x,y,lo)))
                poly.Close();face=BRepBuilderAPI_MakeFace(poly.Wire()).Face()
                tool=BRepPrimAPI_MakePrism(face,gp_Vec(*[(hi-lo)*v for v in n])).Shape()
                assert_void(index.shape,tool,(x1-x0)*(y1-y0)*(hi-lo))
                found.append({'type':'rectangular_through_slot','face_ids':sorted(ids),
                    'context_face_ids':sorted(rim-ids),'component_roles':{'walls':sorted(ids)},
                    'geometry':{'axis_direction':n,'length_mm':x1-x0,'width_mm':y1-y0,
                        'through_depth_mm':hi-lo,'open_end_count':2-closed_ends,
                        'dimensions_source':'computed_from_geometry'}})
            except (ValueError,RuntimeError):continue
    return found


def discover(data, shape, excluded=()):
    """综合发现直壁棱柱型腔、阶梯、多级组合腔与矩形通槽，并处理多加工方向视角与归属冲突。

    核心流程：
    1. 将所有平面按规范几何键聚合成共面连通组，逐组尝试作为底面识别单深度型腔/阶梯；
    2. 合并同一面集上的多视角 L 型阶梯（如水平面与竖直面互为底/壁），保留全部合法的 orientation_alternatives；
    3. 将开口方向一致且在底面/口部相连的独立已验证单元组合为 complex_prismatic_cavity；
    4. 补充识别封闭与开放矩形通槽（同一面集既可看作开放通槽又可看作阶梯时，优先归为通槽并保留 alternative_step_views）；
    5. 凡发生面归属重叠的候选全部弃权。

    参数：
        data (dict): STEP 提取的几何与拓扑结构字典。
        shape (TopoDS_Shape): 单一有效的 OCCT 零件实体。
        excluded (iterable[int]): 已被前置规则占用的面 ID 集合。
    返回值：
        tuple[list[dict], dict]:
            - accepted: 按最小面 ID 排序的已验证棱柱特征列表；
            - summary: 接受统计、拒绝原因映射与歧义面 ID 列表。
    前置假设：
        shape 为单一有效正体积实体。
    """
    index=GeometryIndex(data,shape);excluded=set(excluded);failures={};found=[]
    planes={i for i,f in index.records.items() if f['surface_type']=='Plane'}
    groups=components(planes,index.neighbors,lambda a,b:index.key(a)==index.key(b))
    owner={i:g for g in groups for i in g}
    for ids in groups:
        if set(ids)&excluded:continue
        try:found.append(floor_cell(index,ids,owner,excluded))
        except (ValueError,RuntimeError) as error:failures[','.join(map(str,ids))]=str(error)
    # 单个 L 型开放阶梯在几何上存在两个完全等价的进刀/开口方向；
    # 必须完整保留两套候选尺寸（orientation_alternatives），绝不让遍历顺序随意替工艺员指定加工深度。
    variants={}
    for c in found:variants.setdefault((c['type'],tuple(c['face_ids'])),[]).append(c)
    found=[]
    for (kind,ids),views in variants.items():
        if len(views)==1:
            found.extend(views);continue
        found.append({'type':kind,'face_ids':list(ids),
            'context_face_ids':sorted({i for c in views for i in c['context_face_ids']}),
            'component_roles':{'floor':[],'walls':[],'step_faces':list(ids)},
            'geometry':{'opening_direction':None,'depth_mm':None,
                'orientation_alternatives':[{'floor_face_ids':c['component_roles']['floor'],
                                             **c['geometry']} for c in views],
                'dimensions_source':'computed_from_geometry',
                'scope':'Geometric step with multiple valid access directions; machining depth needs setup selection.'}})
    # 仅组合“开口方向一致”且“一个单元的底面与另一个单元的口部/上下文相接”的独立已验证单元
    graph={k:set() for k in range(len(found))}
    for a,ca in enumerate(found):
        for b in range(a):
            cb=found[b]
            if ca['geometry']['opening_direction'] is None or cb['geometry']['opening_direction'] is None:continue
            if dot(ca['geometry']['opening_direction'],cb['geometry']['opening_direction'])<1-1e-8:continue
            if (set(ca['component_roles']['floor']) & set(cb['context_face_ids']) or
                    set(cb['component_roles']['floor']) & set(ca['context_face_ids'])):
                graph[a].add(b);graph[b].add(a)
    composed=[]
    for cell_ids in components(set(graph),graph):
        cells=[found[k] for k in cell_ids]
        if len(cells)==1:composed.extend(cells);continue
        ids={i for c in cells for i in c['face_ids']}
        # 若子单元之间存在面归属重叠，则拒绝强行吞并，留给后续歧义弃权处理
        if sum(len(c['face_ids']) for c in cells)!=len(ids):continue
        composed.append({'type':'complex_prismatic_cavity','face_ids':sorted(ids),
            'context_face_ids':sorted({i for c in cells for i in c['context_face_ids']}-ids),
            'component_roles':{'floors':sorted(i for c in cells for i in c['component_roles']['floor']),
                               'walls':sorted(i for c in cells for i in c['component_roles']['walls'])},
            'geometry':{'cells':[{'type':c['type'],'face_ids':c['face_ids'],**c['geometry']} for c in cells],
                'dimensions_source':'computed_from_geometry','scope':'Connected exact planar extrusion cells; no arbitrary freeform cavity inference.'}})
    composed+=through_rectangles(index,groups,excluded|{i for c in composed for i in c['face_ids']})
    slots=open_through_slots(index,groups,excluded)
    for slot in slots:
        alternatives=[c for c in composed if c['type'] in ('open_rectangular_step','open_prismatic_step') and
                      set(c['face_ids'])==set(slot['face_ids'])]
        if alternatives:
            slot['geometry']['alternative_step_views']=[c['geometry'] for c in alternatives]
            composed=[c for c in composed if c not in alternatives]
    composed+=slots
    unique={}
    for c in composed:
        key=(c['type'],tuple(c['face_ids']))
        # 双向贯通的开放槽在两个正交方向上均可作为通槽，合并为多方向备选视角
        if key in unique and c['type']=='rectangular_through_slot':
            old=unique[key]
            if 'orientation_alternatives' not in old['geometry']:
                old['geometry']={'axis_direction':None,'length_mm':None,'through_depth_mm':None,
                    'width_mm':c['geometry']['width_mm'],
                    'orientation_alternatives':[dict(old['geometry'])],
                    'dimensions_source':'computed_from_geometry',
                    'scope':'Multiple through directions; setup-specific depth is unspecified.'}
            old['geometry']['orientation_alternatives'].append(dict(c['geometry']))
        else:unique[key]=c
    candidates=list(unique.values())
    counts=Counter(i for c in candidates for i in c['face_ids']);ambiguous={i for i,n in counts.items() if n>1}
    accepted=[c for c in candidates if not set(c['face_ids'])&ambiguous]
    return sorted(accepted,key=lambda c:min(c['face_ids'])),{'accepted_counts':dict(Counter(c['type'] for c in accepted)),
        'rejection_reasons_by_geometry_face_group':failures,'ambiguous_owned_face_ids':sorted(ambiguous),
        'reference_labels_used':False,'scope':'Straight planar walls and planar cells; curved/sloped/filleted interacting walls remain reviewable.'}
