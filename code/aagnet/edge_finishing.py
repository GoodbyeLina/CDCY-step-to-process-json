"""保守解析倒圆（圆角）与倒角（平面斜角、圆锥倒角）发现模块，并提供共享的 GeometryIndex 几何索引。

职责：
- 提供 GeometryIndex 封装，统一管理 OCCT 面/边/曲面适配器、面向材料侧校验、2D 参数曲线 G1 相切检查与几何规范键；
- 在不依赖人工复核标签和经验尺寸上限的前提下，保守识别三类解析过渡面：
  1. 双支撑 G1 相切圆柱倒圆（internal_fillet / external_fillet）；
  2. 圆柱与垂直端面之间的同轴圆锥倒角（conical_chamfer）；
  3. 两平面之间的有界平面倒角（planar_chamfer），含虚拟尖角退让量与母面留存宽度门控。

输入：
- data (dict): STEP 提取的几何与拓扑结构字典。
- shape (TopoDS_Shape): 单一有效的 OCCT 零件实体。
- excluded (set[int] | iterable[int]): 已被前置规则占用的面 ID 集合。

输出：
- tuple[list[dict], dict]:
  - found: 按最小面 ID 与类型排序的已验证边部过渡特征列表；
  - summary: 接受统计、按曲面类型统计的拒绝计数与各面组拒绝原因。
"""
from collections import Counter
from itertools import combinations
import math

from OCP.BRepAdaptor import BRepAdaptor_Surface,BRepAdaptor_Curve,BRepAdaptor_Curve2d
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.TopAbs import TopAbs_FACE,TopAbs_EDGE,TopAbs_IN,TopAbs_OUT
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Pnt
from extract_step import mapped,xyz
from step_features import canonical_axis,close,components,conical_chamfer_geometry,dot,norm,sub

FINISH_TYPES={'internal_fillet','external_fillet','planar_chamfer','conical_chamfer'}


def cross(a,b):
    """计算两个三维向量的叉积（右手系）。

    参数：
        a (sequence[float]): 三维向量 a。
        b (sequence[float]): 三维向量 b。
    返回值：
        list[float]: 叉积向量 a × b。
    前置假设：
        a 与 b 均为长度 3 的数值序列。
    """
    return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]


def unit(v):
    """将三维向量归一化为单位向量；若长度退化（< 1e-10）则抛出 ValueError。

    参数：
        v (sequence[float]): 待归一化的三维向量。
    返回值：
        list[float]: 单位长度方向向量。
    前置假设：
        v 为非零三维向量。
    """
    length=norm(v)
    if length<1e-10:
        raise ValueError('Degenerate direction')
    return [x/length for x in v]


def angle(a,b):
    """计算两个三维非零向量之间的无符号夹角（弧度，范围 [0, pi]）。

    参数：
        a (sequence[float]): 三维向量 a。
        b (sequence[float]): 三维向量 b。
    返回值：
        float: 两向量夹角（弧度）。
    前置假设：
        a、b 非零；内部对点积做 [-1, 1] 钳位以防浮点误差导致 acos 域错误。
    """
    return math.acos(max(-1.,min(1.,dot(unit(a),unit(b)))))


class GeometryIndex:
    """OCCT 拓扑实体与 STEP 提取记录的统一几何查询索引（被 bores / prismatic / outer_profile 复用）。

    职责：
    - 缓存每个面/边的 OCCT 对象与 BRepAdaptor_Surface 适配器，避免重复构造；
    - 提供面向外法向计算、实体内外材料侧验证、特征外边界提取、解析几何合并键以及基于 2D 参数曲线的 G1 相切验证。
    """

    def __init__(self,data,shape):
        """初始化几何索引与全局实体点分类器。

        参数：
            data (dict): STEP 提取的几何与拓扑字典（含 faces、edges）。
            shape (TopoDS_Shape): 单一有效的 OCCT 零件实体。
        返回值：
            None
        前置假设：
            data 中 face/edge 的 id 与 OCCT mapped(shape, TopAbs_FACE/EDGE) 的 1-based 索引严格对应。
        """
        self.data=data;self.shape=shape
        self.records={f['id']:f for f in data['faces']}
        self.edges={e['id']:e for e in data['edges']}
        fm=mapped(shape,TopAbs_FACE);em=mapped(shape,TopAbs_EDGE)
        self.faces={i:TopoDS.Face_s(fm.FindKey(i)) for i in self.records}
        self.edge_shapes={i:TopoDS.Edge_s(em.FindKey(i)) for i in self.edges}
        self.surfaces={i:BRepAdaptor_Surface(f,True) for i,f in self.faces.items()}
        self.neighbors={i:set(f['adjacent_face_ids']) for i,f in self.records.items()}
        self.material_cache={}
        self.classifier=BRepClass3d_SolidClassifier(shape)

    def normal(self,fid,u,v):
        """计算面 fid 在参数坐标 (u, v) 处考虑拓扑朝向后的外法向单位向量。

        OCCT 注意事项：
        - BRepLProp_SLProps 返回的是底层几何曲面的自然法向，不自动翻转 TopAbs_REVERSED 面；
        - 必须根据面的拓扑 orientation 在 REVERSED 时取反，才能保证法向始终指向实体外部（空气侧）。

        参数：
            fid (int): 几何面 ID。
            u (float): 曲面 U 参数值。
            v (float): 曲面 V 参数值。
        返回值：
            list[float]: 指向实体外部的单位法向量。
        前置假设：
            (u, v) 处曲面一阶微商非退化（IsNormalDefined() 为 True）。
        """
        props=BRepLProp_SLProps(self.surfaces[fid],u,v,1,1e-9)
        if not props.IsNormalDefined():
            raise ValueError('Undefined surface normal')
        n=xyz(props.Normal())
        return [-x for x in n] if self.records[fid]['orientation']=='TopAbs_REVERSED' else n

    def material(self,fid):
        """通过在裁剪面内部采样并沿外法向正负偏移，校验面朝向与实体材料分布完全一致（带缓存）。

        为什么要这样做：
        - 直接依赖 STEP 的面朝向在破损或自相交几何上容易出错；
        - 仅在 BRepClass_FaceClassifier 判定为 TopAbs_IN 的裁剪域内点上探测 +epsilon（必须为 TopAbs_OUT）
          和 -epsilon（必须为 TopAbs_IN），且要求至少 3 个一致样本、0 个歧义样本。

        参数：
            fid (int): 待验证的几何面 ID。
        返回值：
            dict: 包含 sample_counts 与 offset_mm 的验证证据字典。
        前置假设：
            self.shape 为单一有效封闭实体；校验不通过时抛出 ValueError。
        """
        if fid in self.material_cache:
            return self.material_cache[fid]
        surf=self.surfaces[fid]
        u0,u1,v0,v1=surf.FirstUParameter(),surf.LastUParameter(),surf.FirstVParameter(),surf.LastVParameter()
        if not all(math.isfinite(x) and abs(x)<1e50 for x in (u0,u1,v0,v1)):
            raise ValueError('Unbounded surface parameters')
        epsilon=max(1e-5,20*self.records[fid]['kernel_tolerance_mm'])
        if epsilon>1e-3:
            raise ValueError('Surface tolerance too large for reliable side probes')
        votes=Counter()
        for fu in (.1,.3,.5,.7,.9):
            for fv in (.1,.3,.5,.7,.9):
                u=u0+(u1-u0)*fu;v=v0+(v1-v0)*fv;p=surf.Value(u,v)
                if BRepClass_FaceClassifier(self.faces[fid],p,1e-7).State()!=TopAbs_IN:
                    continue
                q=xyz(p);n=self.normal(fid,u,v)
                self.classifier.Perform(gp_Pnt(*[q[j]+epsilon*n[j] for j in range(3)]),1e-7)
                plus=self.classifier.State()
                self.classifier.Perform(gp_Pnt(*[q[j]-epsilon*n[j] for j in range(3)]),1e-7)
                minus=self.classifier.State()
                votes['consistent' if plus==TopAbs_OUT and minus==TopAbs_IN else 'ambiguous']+=1
        if votes['consistent']<3 or votes['ambiguous']:
            raise ValueError('Face normal/material side check failed')
        self.material_cache[fid]={'sample_counts':dict(votes),'offset_mm':epsilon}
        return self.material_cache[fid]

    def points(self,eid):
        """沿拓扑边 eid 的参数域均匀采样 6 个三维空间点（含首尾端点）。

        参数：
            eid (int): 拓扑边 ID。
        返回值：
            list[list[float]]: 6 个三维采样点坐标列表（比例 0, 0.2, 0.4, 0.6, 0.8, 1）。
        前置假设：
            eid 为非退化有效边。
        """
        c=BRepAdaptor_Curve(self.edge_shapes[eid]);a,b=c.FirstParameter(),c.LastParameter()
        return [xyz(c.Value(a+(b-a)*f)) for f in (0,.2,.4,.6,.8,1)]

    def boundary(self,ids):
        """提取一组面 ids 的全部流形外边界边及其对应的唯一外部邻接面。

        OCCT 拓扑注意事项：
        - 退化边（如圆锥顶点、球极点）无实际 3D 长度，直接跳过；
        - 组内切分边或周期面闭合接缝边（seam edge）的两侧均属于 owned，external 为空，自动过滤；
        - 其余外边界边必须严格满足流形条件（总关联面数为 2 且外部面唯一），否则抛出 ValueError。

        参数：
            ids (iterable[int]): 特征候选面 ID 集合。
        返回值：
            list[tuple[int, int]]: [(外边界边 ID, 外部邻接面 ID), ...] 列表。
        前置假设：
            ids 为流形实体上的面子集。
        """
        owned=set(ids);result=[]
        for eid in sorted({e for i in ids for e in self.records[i]['edge_ids']}):
            if self.edges[eid]['degenerated']:
                continue
            external=set(self.edges[eid]['face_ids'])-owned
            if not external: # 组内切分边或周期面闭合接缝边，不属于特征外边界
                continue
            if len(external)!=1 or len(self.edges[eid]['face_ids'])!=2:
                raise ValueError('Non-manifold or ambiguous feature boundary')
            result.append((eid,next(iter(external))))
        return result

    def key(self,fid):
        """生成解析面（Plane / Cylinder / Cone）的规范化几何合并键，用于聚合被分割的同曲面面片。

        参数：
            fid (int): 几何面 ID。
        返回值：
            tuple: 含曲面类型、拓扑朝向与保留 6 位小数的规范几何参数的元组；非解析面退化为 (kind, fid) 不参与合并。
        前置假设：
            fid 存在于 self.records 中。
        """
        s=self.surfaces[fid];kind=self.records[fid]['surface_type']
        if kind=='Plane':
            n=xyz(s.Plane().Axis().Direction());_,n=canonical_axis([0,0,0],n)
            values=[*n,dot(n,xyz(s.Plane().Location()))]
        elif kind=='Cylinder':
            c=s.Cylinder();p,d=canonical_axis(xyz(c.Location()),xyz(c.Axis().Direction()))
            values=[*p,*d,c.Radius()]
        elif kind=='Cone':
            c=s.Cone();_,d=canonical_axis([0,0,0],xyz(c.Axis().Direction()))
            values=[*xyz(c.Apex()),*d,abs(c.SemiAngle())]
        else:
            return (kind,fid)
        return (kind,self.records[fid]['orientation'],*(round(x,6) for x in values))

    def tangent(self,eid,a,b):
        """沿公共边 eid 的 2D UV 参数曲线检查两相邻面 a、b 是否达到 G1 相切连续。

        为什么要使用 BRepAdaptor_Curve2d 而不是 3D 点反求 UV：
        - 在周期面（圆柱/圆锥）的接缝边附近，3D 坐标反投影到 UV 域容易产生 2π 跳变或多解；
        - 直接通过 BRepAdaptor_Curve2d(edge, face) 读取边在各自面参数域内的精确 PCurve，
          先校验同一比例参数处的 3D 点重合（防止两面 PCurve 方向相反或参数化失配），
          再校验两面的外法向点积 >= 1 - 1e-8（G1 同向相切）。

        参数：
            eid (int): 面 a 与面 b 的公共拓扑边 ID。
            a (int): 第一个面 ID。
            b (int): 第二个面 ID。
        返回值：
            bool: 5 个内部采样点均满足 3D 位置重合且外法向 G1 同向相切时返回 True。
        前置假设：
            eid 为面 a 与面 b 的非退化公共边。
        """
        ca=BRepAdaptor_Curve2d(self.edge_shapes[eid],self.faces[a])
        cb=BRepAdaptor_Curve2d(self.edge_shapes[eid],self.faces[b])
        tolerance=max(1e-5,5*self.edges[eid]['kernel_tolerance_mm'])
        for f in (.15,.35,.5,.65,.85):
            ua=ca.Value(ca.FirstParameter()+(ca.LastParameter()-ca.FirstParameter())*f)
            ub=cb.Value(cb.FirstParameter()+(cb.LastParameter()-cb.FirstParameter())*f)
            if norm(sub(xyz(self.surfaces[a].Value(ua.X(),ua.Y())),xyz(self.surfaces[b].Value(ub.X(),ub.Y()))))>tolerance:
                return False
            if dot(self.normal(a,ua.X(),ua.Y()),self.normal(b,ub.X(),ub.Y()))<1-1e-8:
                return False
        return True


def fillet(index,ids):
    """校验一组同轴圆柱面片是否构成“双支撑 G1 相切圆柱倒圆（内圆角/外圆角）”。

    参数：
        index (GeometryIndex): 零件几何索引对象。
        ids (list[int]): 几何键相同且连通的圆柱面 ID 列表。
    返回值：
        dict: 校验通过的 internal_fillet 或 external_fillet 特征候选字典。
    前置假设：
        ids 非空且均为 Cylinder；若为整圆圆柱、缺乏两条独立 G1 相切直导轨、圆弧角不在 (1°, 180°) 内、
        面积不匹配或有边超出两条相切导轨所夹扇区，则抛出 ValueError。
    """
    records=index.records;first=records[ids[0]];g=first['geometry'];r=g['radius_mm']
    p,d=canonical_axis(g['axis_point_mm'],g['axis_direction'])
    ts=[dot(q,d) for i in ids for q in records[i]['geometry']['axial_endpoints_mm']]
    lo,hi=min(ts),max(ts);span=hi-lo;area=sum(records[i]['area_mm2'] for i in ids)
    if span<=1e-5 or area>=2*math.pi*r*span-1e-5:
        raise ValueError('Full cylinder is not a two-support fillet')
    rails={}
    for eid,mate in index.boundary(ids):
        e=index.edges[eid]
        if e.get('curve_type')!='Line' or records[mate]['surface_type'] not in ('Plane','Cylinder'):
            continue
        points=index.points(eid)
        if abs(dot(unit(sub(points[-1],points[0])),d))<1-1e-8:
            continue
        owner=next(i for i in e['face_ids'] if i in ids)
        if not index.tangent(eid,owner,mate):
            continue
        key=index.key(mate);rail=rails.setdefault(key,{'faces':set(),'edges':[],'ts':[],'point':points[0]})
        rail['faces'].add(mate);rail['edges'].append(eid);rail['ts'].extend(dot(q,d) for q in points)
    if len(rails)!=2:
        raise ValueError('Fillet needs two distinct tangent longitudinal supports')
    a,b=rails.values()
    overlap=min(max(a['ts']),max(b['ts']))-max(min(a['ts']),min(b['ts']))
    if overlap<=1e-5:
        raise ValueError('Fillet tangent rails do not overlap axially')
    radial=lambda q:unit(sub(q,[p[j]+dot(q,d)*d[j] for j in range(3)]))
    ra,rb=radial(a['point']),radial(b['point']);sweep=angle(ra,rb)
    # 限制倒圆包角严格在 (1°, 180°) 之间：>= 180° 时两径向向量之间的最短扇区会产生歧义，且不属于常规双支撑倒圆
    if not math.radians(1)<sweep<math.pi-1e-8:
        raise ValueError('Fillet support sweep is ambiguous or unsupported')
    if not r*sweep*overlap-1e-4<=area<=r*sweep*span+1e-4:
        raise ValueError('Fillet area disagrees with its tangent rails and axial range')
    for i in ids:
        index.material(i)
        for eid in records[i]['edge_ids']:
            if index.edges[eid]['degenerated']:continue
            # 确认倒圆面片的每一条非退化边都落在 ra 与 rb 所张成的劣弧扇区内部，防止优弧/反向回绕面片混入
            if any(angle(ra,radial(q))+angle(radial(q),rb)>sweep+1e-4 for q in index.points(eid)):
                raise ValueError('Cylinder patch extends outside the tangent fillet sector')
    kind='internal_fillet' if first['orientation']=='TopAbs_REVERSED' else 'external_fillet'
    return {'type':kind,'face_ids':ids,'context_face_ids':sorted(a['faces']|b['faces']),
        'component_roles':{'rounded_wall':ids},'geometry':{'radius_mm':r,'axis_point_mm':p,'axis_direction':d,
            'axial_span_mm':span,'tangent_core_span_mm':overlap,'angular_sweep_deg':math.degrees(sweep),
            'tangent_support_face_ids':sorted(a['faces']|b['faces']),
            'tangent_boundary_edge_ids':sorted(a['edges']+b['edges']),
            'dimension_note':'Axial face extent, not tool travel or a design annotation.'}}


def conical_chamfer(index,ids):
    """校验一组同轴圆锥面片是否构成圆柱与垂直端面之间的圆锥倒角（conical_chamfer）。

    参数：
        index (GeometryIndex): 零件几何索引对象。
        ids (list[int]): 几何键相同且连通的圆锥面 ID 列表。
    返回值：
        dict: 校验通过的 conical_chamfer 特征候选字典。
    前置假设：
        ids 非空且均为 Cone；各面片轴向/径向退让量、倒角角度和半径边界必须一致，且同时邻接轴向圆柱与垂直圆边端面。
    """
    parts=[conical_chamfer_geometry(index.data,index.shape,i) for i in ids]
    g=parts[0]
    for part in parts[1:]:
        for key in ('axial_setback_mm','radial_setback_mm','chamfer_angle_deg'):
            if not close(part[key],g[key]):raise ValueError('Conical bevel patches have different extents')
        if any(not close(a,b) for a,b in zip(part['radius_bounds_mm'],g['radius_bounds_mm'])):
            raise ValueError('Conical bevel patches have different radii')
    planes=set();cylinders={i for part in parts for i in part['adjacent_cylindrical_face_ids']}
    for eid,mate in index.boundary(ids):
        f=index.records[mate]
        if f['surface_type']=='Plane' and abs(dot(f['geometry']['surface_normal'],g['axis_direction']))>1-1e-8 and index.edges[eid].get('curve_type')=='Circle':
            planes.add(mate)
    if not planes or not cylinders:
        raise ValueError('Conical bevel needs an axial cylinder and perpendicular planar rim')
    for i in ids:index.material(i)
    return {'type':'conical_chamfer','face_ids':ids,'context_face_ids':sorted(planes|cylinders),
        'component_roles':{'bevel_strip':ids},'geometry':{**g,'adjacent_cylindrical_face_ids':sorted(cylinders),
            'planar_rim_face_ids':sorted(planes)}}


def plane_chamfer(index,ids):
    """校验一组共面平面面片是否构成两母平面之间的有界平面倒角（planar_chamfer）。

    核心防误判机制（虚拟尖角退让 + 母面尺度门控）：
    - 在无限平面意义下，两块小倒角之间夹着的一块大斜面/毛坯面与“真正的倒角条带”具有完全相同的交线模式；
    - 本函数先用克莱姆法则联立两母平面与法截平面求得“虚拟尖角”坐标，计算倒角在两母面上的退让距离（setback）；
    - 再要求每个候选母面沿横向保留的实际宽度严格大于对应退让量（support_width > setback），以此将大斜面挡在门外。

    参数：
        index (GeometryIndex): 零件几何索引对象。
        ids (list[int]): 几何键相同且连通的平面面 ID 列表。
    返回值：
        dict: 存在唯一有效母面对时返回 planar_chamfer 特征候选字典，否则抛出 ValueError。
    前置假设：
        ids 非空且均为 Plane。
    """
    f=index.records[ids[0]];normal=f['geometry']['surface_normal'];boundary=index.boundary(ids)
    supports={}
    for eid,mate in boundary:
        other=index.records[mate]
        if other['surface_type']!='Plane' or index.edges[eid].get('curve_type')!='Line':continue
        n=other['geometry']['surface_normal']
        cosine=abs(dot(normal,n))
        # 候选母面与倒角面既不能平行也不能垂直（夹角严格在 (0°, 90°) 内）
        if not 1e-6<cosine<1-1e-6:continue
        row=supports.setdefault(index.key(mate),{'normal':n,'point':other['geometry']['point_mm'],'faces':set(),'edges':[]})
        row['faces'].add(mate);row['edges'].append(eid)
    hypotheses=[]
    for a,b in combinations(supports.values(),2):
        n1,n2=a['normal'],b['normal'];direction=cross(n1,n2)
        if norm(direction)<1e-6:continue
        d=unit(direction)
        # 倒角面法向必须垂直于两母面的交线方向 d（三面共棱线方向）
        if abs(dot(normal,d))>1e-8:continue
        pa=[q for eid in a['edges'] for q in index.points(eid)]
        pb=[q for eid in b['edges'] for q in index.points(eid)]
        if any(abs(dot(unit(sub(index.points(eid)[-1],index.points(eid)[0])),d))<1-1e-8 for eid in a['edges']+b['edges']):continue
        # w 为倒角面内垂直于棱线方向 d 的横向宽度轴；两条导轨在 w 方向上应各自共线且分居条带两侧
        w=unit(cross(normal,d));wa=sum(dot(q,w) for q in pa)/len(pa);wb=sum(dot(q,w) for q in pb)/len(pb)
        if abs(wa-wb)<1e-5:continue
        if any(abs(dot(q,w)-v)>1e-5 for points,v in ((pa,wa),(pb,wb)) for q in points):continue
        ta=[dot(q,d) for q in pa];tb=[dot(q,d) for q in pb]
        lower=max(min(ta),min(tb));upper=min(max(ta),max(tb))
        if upper-lower<=1e-5:continue
        rail_edges=set(a['edges']+b['edges']);points=[];valid=True
        for eid,_ in boundary:
            qs=index.points(eid);points.extend(qs)
            # 所有边界点不得越出两条导轨之间的宽度范围 [min(wa,wb), max(wa,wb)]，且非导轨端边只能位于重叠区间之外
            if any(not min(wa,wb)-1e-5<=dot(q,w)<=max(wa,wb)+1e-5 for q in qs):valid=False;break
            if eid not in rail_edges and not (all(dot(q,d)<=lower+1e-5 for q in qs) or all(dot(q,d)>=upper-1e-5 for q in qs)):
                valid=False;break
        if not valid:continue
        span=max(dot(q,d) for q in points)-min(dot(q,d) for q in points)
        area=sum(index.records[i]['area_mm2'] for i in ids);width=abs(wa-wb)
        if not width*(upper-lower)-1e-4<=area<=width*span+1e-4:continue
        # 在每条导轨接触点所在的同一轴向截面上，联立三平面方程求解两母面延伸后的“虚拟尖角”坐标，得到精确退让量 setback
        det=dot(n1,cross(n2,d));setbacks=[]
        for contact in (pa[0],pb[0]):
            constants=[dot(n1,a['point']),dot(n2,b['point']),dot(d,contact)]
            vectors=[cross(n2,d),cross(d,n1),cross(n1,n2)]
            corner=[sum(c*v[j] for c,v in zip(constants,vectors))/det for j in range(3)]
            setbacks.append(norm(sub(contact,corner)))
        if min(setbacks)<=1e-5:continue
        # 保守的母面尺度门控：夹在两条小边倒角之间的大毛坯面/大斜面同样满足上述无限平面关系，
        # 因此要求每个候选母面沿横向保留的实体宽度必须严格大于对应退让量（这只是几何尺度防误判门控，不代表推断设计意图）。
        support_widths=[]
        for row,contact in ((a,pa[0]),(b,pb[0])):
            transverse=unit(cross(row['normal'],d))
            support_points=[q for i in row['faces'] for eid in index.records[i]['edge_ids']
                            if not index.edges[eid]['degenerated'] for q in index.points(eid)]
            support_widths.append(max(abs(dot(sub(q,contact),transverse)) for q in support_points))
        if any(s+1e-5>=w for s,w in zip(setbacks,support_widths)):continue
        # 仅当两母面正交（90°）且两侧退让量相等时，才报出对称倒角 C 尺寸（c_size_mm）
        c_size=setbacks[0] if abs(dot(n1,n2))<1e-8 and close(*setbacks) else None
        hypotheses.append({'type':'planar_chamfer','face_ids':ids,'context_face_ids':sorted(a['faces']|b['faces']),
            'component_roles':{'bevel_strip':ids},'geometry':{'setback_a_mm':setbacks[0],'setback_b_mm':setbacks[1],
                'c_size_mm':c_size,'angle_to_support_a_deg':math.degrees(math.acos(abs(dot(normal,n1)))),
                'angle_to_support_b_deg':math.degrees(math.acos(abs(dot(normal,n2)))),
                'strip_width_mm':width,'axial_span_mm':span,'verified_core_span_mm':upper-lower,
                'support_available_widths_mm':support_widths,'support_scale_policy':'setback is strictly smaller than retained parent width',
                'edge_direction':d,'support_a_face_ids':sorted(a['faces']),'support_b_face_ids':sorted(b['faces']),
                'boundary_rail_edge_ids':sorted(rail_edges),
                'dimension_note':'Geometric bevel between two planes; feature intent and tool travel not inferred.'}})
    if len(hypotheses)!=1:
        raise ValueError('Planar bevel lacks a unique pair of bounded supporting rails')
    for i in ids:index.material(i)
    return hypotheses[0]


def discover(data,shape,excluded):
    """在尚未被占用的解析面（Cylinder / Cone / Plane）中搜索并验证倒圆与倒角特征。

    参数：
        data (dict): STEP 提取的几何与拓扑结构字典。
        shape (TopoDS_Shape): 单一有效的 OCCT 零件实体。
        excluded (set[int]): 已被前置规则占用的面 ID 集合。
    返回值：
        tuple[list[dict], dict]:
            - 已验证的边部倒圆/倒角特征列表；
            - 统计与拒绝原因摘要字典。
    前置假设：
        shape 为单一有效正体积实体。
    """
    index=GeometryIndex(data,shape);found=[];rejected=Counter();failures={}
    eligible={i for i in index.records if i not in excluded and index.records[i]['surface_type'] in ('Cylinder','Cone','Plane')}
    groups=components(eligible,index.neighbors,lambda a,b:index.key(a)==index.key(b))
    for ids in groups:
        kind=index.records[ids[0]]['surface_type']
        try:
            candidate={'Cylinder':fillet,'Cone':conical_chamfer,'Plane':plane_chamfer}[kind](index,ids)
        except (ValueError,RuntimeError) as error:
            rejected[kind]+=1;failures[','.join(map(str,ids))]=str(error);continue
        candidate['geometry'].update(dimensions_source='computed_from_geometry',
            semantic_scope='Analytic geometric transition only; no machining history or design tolerances inferred.')
        candidate['material_evidence']={str(i):index.material(i) for i in ids}
        found.append(candidate)
    return sorted(found,key=lambda f:(min(f['face_ids']),f['type'])),{
        'accepted_counts':dict(Counter(f['type'] for f in found)),'rejected_group_counts':dict(rejected),
        'rejection_reasons_by_geometry_face_group':failures,'reference_labels_used':False,
        'scope':'Cylindrical two-support fillets, planar two-support bevels, conical cylinder/plane bevels; other surfaces remain reviewable.'}
