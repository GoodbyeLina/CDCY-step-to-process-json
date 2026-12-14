"""仅依据提取出的 JSON 反向重建 STEP 三维模型并执行回读自检。

重要原则：
- 重建过程只读取 JSON 文件，绝不读取原 STEP 模型，用于检验 JSON 中的几何/拓扑信息是否完备准确。

支持两种重建模式（在 build() 中自动选择）：
1. 通用精确 B-Rep 重建（build_brep）：当 JSON 包含完整 B-Rep 字段（边端点、3D 曲线、
   有序内外环 wires、自由曲面与必要的 2D pcurve）时启用，支持任意解析面与自由曲面零件。
2. 传统等厚支架特征重建（回退模式）：兼容未含完整 B-Rep 字段的旧版 JSON，仅支持
   单贯穿内圆角 + 坐标轴对齐通孔/长圆通槽的等厚直壁件。
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import tempfile

from OCP.BRep import BRep_Builder
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepLib import BRepLib
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.GC import GC_MakeArcOfCircle
from OCP.GProp import GProp_GProps
from OCP.Geom import (Geom_BezierCurve, Geom_BezierSurface, Geom_BSplineCurve,
                      Geom_BSplineSurface, Geom_Circle, Geom_ConicalSurface,
                      Geom_CylindricalSurface, Geom_Ellipse, Geom_Line,
                      Geom_Plane, Geom_SphericalSurface, Geom_ToroidalSurface)
from OCP.Geom2d import (Geom2d_BezierCurve, Geom2d_BSplineCurve, Geom2d_Circle,
                        Geom2d_Ellipse, Geom2d_Line)
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
from OCP.ShapeFix import ShapeFix_Edge, ShapeFix_Wire
from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal, TColStd_Array2OfReal
from OCP.TColgp import TColgp_Array1OfPnt, TColgp_Array1OfPnt2d, TColgp_Array2OfPnt
from OCP.TopAbs import TopAbs_FORWARD, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Edge, TopoDS_Face, TopoDS_Shell, TopoDS_Solid, TopoDS_Vertex, TopoDS_Wire
from OCP.gp import gp_Ax2, gp_Ax2d, gp_Ax22d, gp_Ax3, gp_Dir, gp_Dir2d, gp_Pnt, gp_Pnt2d, gp_Vec


def require(ok, message):
    if not ok:
        raise ValueError(message)


def axis(v):
    k = max(range(3), key=lambda i: abs(v[i]))
    require(abs(abs(v[k])-1) < 1e-8 and all(abs(v[i]) < 1e-8 for i in range(3) if i != k),
            'Expected coordinate-aligned unit axis')
    return k


def point(v):
    return tuple(round(t, 9) for t in v)


def offset(p, i, distance):
    q = list(p)
    q[i] += distance
    return point(q)


def prism(segments, k, length):
    # Each segment is a pair of endpoints or a three-point circular arc.
    wire = BRepBuilderAPI_MakeWire()
    for segment in segments:
        pts = [gp_Pnt(*p) for p in segment]
        if len(pts) == 2:
            edge = BRepBuilderAPI_MakeEdge(*pts)
        else:
            edge = BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(*pts).Value())
        wire.Add(edge.Edge())
        require(wire.IsDone(), 'Disconnected cross-section')
    require(wire.Wire().Closed(), 'Open section')
    face = BRepBuilderAPI_MakeFace(wire.Wire(), True).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(*offset((0,0,0), k, length))).Shape()


def blank(data, features, fillet):
    g = fillet['geometry']
    k = axis(g['axis_direction'])
    box = data['overall']['axis_aligned_bbox_mm']
    lo, hi = point(box['min']), point(box['max'])
    length = hi[k]-lo[k]
    require(abs(g['axial_span_mm']-length) < 1e-6, 'Fillet does not span the bracket')
    owned = {i for f in features for i in f['face_ids']}
    sides, caps = [], []
    for f in data['faces']:
        if f['id'] in owned:
            continue
        require(f['surface_type']=='Plane', 'Unsupported exterior surface')
        start, end = (point(f['bbox_mm'][key]) for key in ('min','max'))
        if axis(f['geometry']['surface_normal']) == k:
            caps.append(start[k])
            continue
        require(start[k]==lo[k] and end[k]==hi[k], 'Exterior wall is not full thickness')
        sides.append((start, offset(end,k,-length)))
    require(sorted(caps)==[lo[k],hi[k]], 'Expected two planar end faces')
    # Chain the trimmed side segments. The two unmatched ends delimit the fillet.
    degree = Counter(p for side in sides for p in side)
    ends = [p for p,n in degree.items() if n==1]
    require(len(ends)==2 and max(degree.values())==2, 'Ambiguous exterior boundary')
    a,b = ends
    center = list(point(g['axis_point_mm']))
    center[k] = lo[k]
    r = g['radius_mm']
    require(all(abs(math.dist(p,center)-r)<1e-6 for p in ends)
            and abs(math.dist(a,b)-math.sqrt(2)*r)<1e-6, 'Inconsistent fillet tangencies')
    middle = tuple(c+(x+y-2*c)/math.sqrt(2) for c,x,y in zip(center,a,b))
    section = [(a,middle,b)]
    while sides:
        p = section[-1][-1]
        matches = [pair for pair in sides if p in pair]
        require(len(matches)==1, 'Missing or ambiguous next side')
        pair = matches[0]
        sides.remove(pair)
        section.append(pair if pair[0]==p else pair[::-1])
    return prism(section,k,length)


def cutter(feature, faces):
    g = feature['geometry']
    k = axis(g['axis_direction'])
    a,b = sorted(map(point,g['axial_endpoints_mm']),key=lambda p:p[k])
    require(abs(b[k]-a[k]-g['depth_mm'])<1e-6 and g['end_conditions']==['open','open'],
            'Expected a complete through cut')
    # Extend both ends beyond the wall to avoid coplanar Boolean boundaries.
    p = offset(a,k,-0.1)
    length = b[k]-a[k]+0.2
    walls = [faces[i] for i in feature['face_ids'] if faces[i]['surface_type']=='Cylinder']
    if feature['type']=='through_hole':
        r = g['diameter_mm']/2
        i,j = [n for n in range(3) if n!=k]
        # Preserve the split between two semi-cylindrical walls where possible.
        if walls and walls[0]['bbox_mm']['size'][i] > walls[0]['bbox_mm']['size'][j]:
            i,j = j,i
        u,v = offset(p,j,r), offset(p,j,-r)
        return prism([(u,offset(p,i,r),v),(v,offset(p,i,-r),u)],k,length)
    i = axis(g['length_direction'])
    require(i!=k, 'Slot axis parallel to cut')
    j = 3-i-k
    r, half = g['width_mm']/2, g['straight_length_mm']/2
    require(half>0 and abs(2*(half+r)-g['overall_length_mm'])<1e-6, 'Invalid slot')
    segments = []
    for sign in (1,-1):
        c = offset(p,i,sign*half)
        tip = offset(c,i,sign*r)
        u,v = offset(c,j,sign*r), offset(c,j,-sign*r)
        count = sum(abs(w['geometry']['axis_point_mm'][i]-c[i])<1e-6 for w in walls)
        require(count in (1,2), 'Unsupported end wall split')
        if count==2:
            dr = sign*r/math.sqrt(2)
            q = offset(c,i,dr)
            segments.extend([(u,offset(q,j,dr),tip),(tip,offset(q,j,-dr),v)])
        else:
            segments.append((u,tip,v))
        segments.append((v,offset(v,i,-2*sign*half)))
    return prism(segments,k,length)


def _orient(name):
    """将 JSON 中的朝向字符串转换为 OCCT TopAbs_Orientation 枚举。"""
    return TopAbs_REVERSED if name == 'TopAbs_REVERSED' else TopAbs_FORWARD


def _ax3(origin, main_dir, x_dir, direct=True):
    """还原解析曲面的局部坐标架 gp_Ax3；左手系（direct=False）时翻转 Y 轴以匹配原参数化。"""
    ax = gp_Ax3(gp_Pnt(*origin), gp_Dir(*main_dir), gp_Dir(*x_dir))
    if not direct:
        ax.YReverse()
    return ax


def _arr1_real(vals):
    """将 Python 浮点列表转换为 OCCT 1-based 一维实数数组。"""
    arr = TColStd_Array1OfReal(1, len(vals))
    for i, v in enumerate(vals, 1):
        arr.SetValue(i, float(v))
    return arr


def _arr1_int(vals):
    """将 Python 整数列表转换为 OCCT 1-based 一维整数数组（如节点重数）。"""
    arr = TColStd_Array1OfInteger(1, len(vals))
    for i, v in enumerate(vals, 1):
        arr.SetValue(i, int(v))
    return arr


def _arr1_pnt(pts):
    """将三维坐标列表转换为 OCCT 1-based 三维控制点数组。"""
    arr = TColgp_Array1OfPnt(1, len(pts))
    for i, p in enumerate(pts, 1):
        arr.SetValue(i, gp_Pnt(*p))
    return arr


def _arr1_pnt2d(pts):
    """将二维 UV 坐标列表转换为 OCCT 1-based 二维控制点数组。"""
    arr = TColgp_Array1OfPnt2d(1, len(pts))
    for i, p in enumerate(pts, 1):
        arr.SetValue(i, gp_Pnt2d(*p))
    return arr


def _make_surface(face_rec):
    """根据 faces[] 中的单条面记录重建对应的 OCCT 无限/自由曲面（Geom_Surface）。"""
    st = face_rec['surface_type']
    g = face_rec['geometry']
    if st == 'Plane':
        return Geom_Plane(_ax3(g['point_mm'], g['surface_normal'], g['x_direction'], g.get('direct', True)))
    if st == 'Cylinder':
        return Geom_CylindricalSurface(_ax3(g['axis_point_mm'], g['axis_direction'], g['x_direction'], g.get('direct', True)), g['radius_mm'])
    if st == 'Cone':
        return Geom_ConicalSurface(_ax3(g['axis_point_mm'], g['axis_direction'], g['x_direction'], g.get('direct', True)), g['semi_angle_rad'], g['reference_radius_mm'])
    if st == 'Sphere':
        return Geom_SphericalSurface(_ax3(g['center_mm'], g['axis_direction'], g['x_direction'], g.get('direct', True)), g['radius_mm'])
    if st == 'Torus':
        return Geom_ToroidalSurface(_ax3(g['center_mm'], g['axis_direction'], g['x_direction'], g.get('direct', True)), g['major_radius_mm'], g['minor_radius_mm'])
    if st == 'BSplineSurface':
        poles = g['poles']
        nu, nv = len(poles), len(poles[0])
        p_arr = TColgp_Array2OfPnt(1, nu, 1, nv)
        for u in range(nu):
            for v in range(nv):
                p_arr.SetValue(u + 1, v + 1, gp_Pnt(*poles[u][v]))
        uk, um = _arr1_real(g['u_knots']), _arr1_int(g['u_multiplicities'])
        vk, vm = _arr1_real(g['v_knots']), _arr1_int(g['v_multiplicities'])
        if 'weights' in g:
            w = g['weights']
            w_arr = TColStd_Array2OfReal(1, nu, 1, nv)
            for u in range(nu):
                for v in range(nv):
                    w_arr.SetValue(u + 1, v + 1, float(w[u][v]))
            return Geom_BSplineSurface(p_arr, w_arr, uk, vk, um, vm, g['u_degree'], g['v_degree'], g['u_periodic'], g['v_periodic'])
        return Geom_BSplineSurface(p_arr, uk, vk, um, vm, g['u_degree'], g['v_degree'], g['u_periodic'], g['v_periodic'])
    if st == 'BezierSurface':
        poles = g['poles']
        nu, nv = len(poles), len(poles[0])
        p_arr = TColgp_Array2OfPnt(1, nu, 1, nv)
        for u in range(nu):
            for v in range(nv):
                p_arr.SetValue(u + 1, v + 1, gp_Pnt(*poles[u][v]))
        if 'weights' in g:
            w = g['weights']
            w_arr = TColStd_Array2OfReal(1, nu, 1, nv)
            for u in range(nu):
                for v in range(nv):
                    w_arr.SetValue(u + 1, v + 1, float(w[u][v]))
            return Geom_BezierSurface(p_arr, w_arr)
        return Geom_BezierSurface(p_arr)
    raise ValueError(f'Unsupported surface_type for B-Rep rebuild: {st}')


def _make_curve3d(edge_rec):
    """根据 edges[] 中的单条边记录重建 3D 曲线（Geom_Curve）。"""
    ct = edge_rec['curve_type']
    c = edge_rec['curve']
    if ct == 'Line':
        return Geom_Line(gp_Pnt(*c['point_mm']), gp_Dir(*c['direction']))
    if ct == 'Circle':
        return Geom_Circle(gp_Ax2(gp_Pnt(*c['center_mm']), gp_Dir(*c['axis_direction']), gp_Dir(*c['x_direction'])), c['radius_mm'])
    if ct == 'Ellipse':
        return Geom_Ellipse(gp_Ax2(gp_Pnt(*c['center_mm']), gp_Dir(*c['axis_direction']), gp_Dir(*c['x_direction'])), c['major_radius_mm'], c['minor_radius_mm'])
    if ct == 'BSplineCurve':
        poles = _arr1_pnt(c['poles'])
        knots, mults = _arr1_real(c['knots']), _arr1_int(c['multiplicities'])
        if 'weights' in c:
            return Geom_BSplineCurve(poles, _arr1_real(c['weights']), knots, mults, c['degree'], c['periodic'])
        return Geom_BSplineCurve(poles, knots, mults, c['degree'], c['periodic'])
    if ct == 'BezierCurve':
        poles = _arr1_pnt(c['poles'])
        if 'weights' in c:
            return Geom_BezierCurve(poles, _arr1_real(c['weights']))
        return Geom_BezierCurve(poles)
    raise ValueError(f'Unsupported curve_type for B-Rep rebuild: {ct}')


def _make_curve2d(pc):
    """根据 wire 边记录中的 pcurve 字典重建曲面 UV 空间中的 2D 曲线（Geom2d_Curve）。"""
    ct = pc['curve_type']
    if ct == 'Line':
        return Geom2d_Line(gp_Pnt2d(*pc['point_uv']), gp_Dir2d(*pc['direction_uv']))
    if ct == 'Circle':
        return Geom2d_Circle(gp_Ax22d(gp_Pnt2d(*pc['center_uv']), gp_Dir2d(*pc['x_direction_uv']), gp_Dir2d(*pc['y_direction_uv'])), pc['radius'])
    if ct == 'Ellipse':
        return Geom2d_Ellipse(gp_Ax22d(gp_Pnt2d(*pc['center_uv']), gp_Dir2d(*pc['x_direction_uv']), gp_Dir2d(*pc['y_direction_uv'])), pc['major_radius'], pc['minor_radius'])
    if ct == 'BSplineCurve':
        poles = _arr1_pnt2d(pc['poles'])
        knots, mults = _arr1_real(pc['knots']), _arr1_int(pc['multiplicities'])
        if 'weights' in pc:
            return Geom2d_BSplineCurve(poles, _arr1_real(pc['weights']), knots, mults, pc['degree'], pc['periodic'])
        return Geom2d_BSplineCurve(poles, knots, mults, pc['degree'], pc['periodic'])
    if ct == 'BezierCurve':
        poles = _arr1_pnt2d(pc['poles'])
        if 'weights' in pc:
            return Geom2d_BezierCurve(poles, _arr1_real(pc['weights']))
        return Geom2d_BezierCurve(poles)
    raise ValueError(f'Unsupported 2D pcurve type: {ct}')


def has_full_brep(data):
    """判断 JSON 是否包含完整 B-Rep 重建所需的全部字段（面环 wires、边端点与 3D 曲线）。"""
    faces = data.get('faces') or []
    edges = data.get('edges') or []
    return (bool(faces) and all('wires' in f for f in faces)
            and all('vertex_ids' in e and (e.get('degenerated') or 'curve' in e) for e in edges))


def build_brep(data):
    """纯几何 + 拓扑的精确 B-Rep 重建（不读取原 STEP，不依赖特征识别结果）。

    重建流程：
    1. 先构建全局共享的 TopoDS_Vertex，确保相邻边共用同一顶点对象。
    2. 构建全局共享的 TopoDS_Edge（区分普通 3D 曲线边与圆锥尖端等退化边），绑定起止顶点与参数范围。
    3. 逐面创建 FORWARD 朝向的 TopoDS_Face：
       - 对 JSON 中显式保存了 2D pcurve 的边（退化边、接缝边、自由曲面边）直接绑定原 pcurve；
         其中同一边在面内正反各出现一次的接缝边，使用 OCCT 双 pcurve 接口 UpdateEdge(e, c_fwd, c_rev, face, tol)。
       - 其余普通解析面边通过 ShapeFix_Edge.FixAddPCurve 投影生成 pcurve，并用 FixShifted() 修复周期面 2pi 偏移。
       - 按 wire 顺序挂接边（因提取时边朝向已合成 wire 朝向，此处 wire 以 FORWARD 加入 face），最后按 face.orientation 翻转面。
    4. 按 topology.solids -> shells -> face_ids 组装闭合壳与实体，并调用 BRepLib.SameParameter_s 统一参数精度。
    """
    require(data['units']['length'] == 'mm', 'Only millimetres are supported')
    builder = BRep_Builder()
    # 1. 重建全局共享顶点表。
    verts = {}
    for vrec in data['vertices']:
        v = TopoDS_Vertex()
        tol = float(vrec.get('kernel_tolerance_mm', 1e-7))
        builder.MakeVertex(v, gp_Pnt(*vrec['point_mm']), tol)
        verts[vrec['id']] = v

    # 2. 重建全局共享边表（相邻面直接引用同一个 TopoDS_Edge 实例，天然保证拓扑水密）。
    edges = {}
    edge_tols = {}
    for erec in data['edges']:
        e = TopoDS_Edge()
        tol = float(erec.get('kernel_tolerance_mm', 1e-7))
        edge_tols[erec['id']] = tol
        if erec.get('degenerated'):
            # 退化边无 3D 曲线（如圆锥顶点/球面极点），具体 2D pcurve 在建面阶段绑定。
            builder.MakeEdge(e)
            builder.Degenerated(e, True)
            builder.UpdateEdge(e, tol)
        else:
            curve = _make_curve3d(erec)
            t0, t1 = erec['parameter_bounds']
            builder.MakeEdge(e, curve, tol)
            builder.Range(e, float(t0), float(t1))
        v1_id, v2_id = erec['vertex_ids']
        if v1_id is not None:
            builder.Add(e, TopoDS.Vertex_s(verts[v1_id].Oriented(TopAbs_FORWARD)))
        if v2_id is not None:
            builder.Add(e, TopoDS.Vertex_s(verts[v2_id].Oriented(TopAbs_REVERSED)))
        edges[erec['id']] = e

    # 3. 逐面重建曲面与内外环边界。
    sfe = ShapeFix_Edge()
    built_faces = {}
    for frec in data['faces']:
        surf = _make_surface(frec)
        ftol = float(frec.get('kernel_tolerance_mm', 1e-7))
        face = TopoDS_Face()
        builder.MakeFace(face, surf, ftol)

        # 先收集该面上所有显式记录了 2D pcurve 的边（退化边、接缝边或自由曲面边）。
        pcurves_by_edge = {}
        for wrec in frec['wires']:
            for item in wrec['edges']:
                if 'pcurve' in item:
                    pcurves_by_edge.setdefault(item['edge_id'], []).append((item['orientation'], item['pcurve']))

        for eid, pcs in pcurves_by_edge.items():
            eobj = edges[eid]
            etol = edge_tols[eid]
            if len(pcs) == 1:
                _, pc = pcs[0]
                c2 = _make_curve2d(pc)
                p0, p1 = pc['parameter_bounds']
                builder.UpdateEdge(eobj, c2, face, etol)
                builder.Range(eobj, face, float(p0), float(p1))
            elif len(pcs) == 2:
                # 接缝边在同一面内以 FORWARD/REVERSED 各出现一次，必须成对写入两条 pcurve。
                by_ori = {ori: pc for ori, pc in pcs}
                pc_fwd = by_ori.get('TopAbs_FORWARD', pcs[0][1])
                pc_rev = by_ori.get('TopAbs_REVERSED', pcs[1][1])
                c_fwd, c_rev = _make_curve2d(pc_fwd), _make_curve2d(pc_rev)
                p0, p1 = pc_fwd['parameter_bounds']
                builder.UpdateEdge(eobj, c_fwd, c_rev, face, etol)
                builder.Range(eobj, face, float(p0), float(p1))

        for wrec in frec['wires']:
            wire = TopoDS_Wire()
            builder.MakeWire(wire)
            for item in wrec['edges']:
                eobj = edges[item['edge_id']]
                if item['edge_id'] not in pcurves_by_edge:
                    # 普通解析面边由 3D 曲线反投影补齐 2D pcurve。
                    sfe.FixAddPCurve(eobj, face, False, edge_tols[item['edge_id']])
                builder.Add(wire, TopoDS.Edge_s(eobj.Oriented(_orient(item['orientation']))))
            wire.Closed(True)
            if any(item['edge_id'] not in pcurves_by_edge for item in wrec['edges']):
                # 仅当存在新投影的 pcurve 时修正周期面 UV 跨接缝 2pi 偏移。
                ShapeFix_Wire(wire, face, ftol).FixShifted()
            builder.Add(face, wire)

        if frec['orientation'] == 'TopAbs_REVERSED':
            face = TopoDS.Face_s(face.Oriented(TopAbs_REVERSED))
        built_faces[frec['id']] = face

    # 4. 组装 Shell 与 Solid（若旧数据缺少 topology 字段，默认把所有面装入单个闭合壳）。
    topo = data.get('topology') or {}
    solids_spec = topo.get('solids') or []
    built_solids = []
    if solids_spec:
        for srec in solids_spec:
            solid = TopoDS_Solid()
            builder.MakeSolid(solid)
            for shrec in srec['shells']:
                shell = TopoDS_Shell()
                builder.MakeShell(shell)
                for fid in shrec['face_ids']:
                    builder.Add(shell, built_faces[fid])
                shell.Closed(True)
                builder.Add(solid, TopoDS.Shell_s(shell.Oriented(_orient(shrec.get('orientation', 'TopAbs_FORWARD')))))
            if srec.get('orientation') == 'TopAbs_REVERSED':
                solid = TopoDS.Solid_s(solid.Oriented(TopAbs_REVERSED))
            built_solids.append(solid)
    else:
        shell = TopoDS_Shell()
        builder.MakeShell(shell)
        for f in built_faces.values():
            builder.Add(shell, f)
        shell.Closed(True)
        solid = TopoDS_Solid()
        builder.MakeSolid(solid)
        builder.Add(solid, shell)
        built_solids.append(solid)

    if len(built_solids) == 1:
        shape = built_solids[0]
    else:
        shape = TopoDS_Compound()
        builder.MakeCompound(shape)
        for s in built_solids:
            builder.Add(shape, s)
    # 统一同步 3D 曲线与 2D pcurve 的参数化容差，保证 BRepCheck 合法。
    BRepLib.SameParameter_s(shape)
    return shape


def build(data):
    """构建实体入口：优先走通用精确 B-Rep 重建，旧版 JSON 自动回退到等厚支架特征重建。"""
    if has_full_brep(data):
        return build_brep(data)
    require(data['units']['length']=='mm', 'Only millimetres are supported')
    features = data['manufacturing']['features']
    faces = {f['id']:f for f in data['faces']}
    for f in features:
        require(f['status'] in ('human_confirmed','geometry_checks_passed','validated_simple_geometry')
                and f['type'] in ('internal_fillet','through_hole','through_obround_slot'),
                'Unsupported or unresolved feature '+f['id'])
    rounds = [f for f in features if f['type']=='internal_fillet']
    require(len(rounds)==1, 'Expected one internal fillet')
    shape = blank(data,features,rounds[0])
    for f in features:
        if f['type']=='internal_fillet':
            continue
        op = BRepAlgoAPI_Cut(shape,cutter(f,faces))
        require(op.IsDone(),'Cut failed: '+f['id'])
        shape = op.Shape()
    return shape


def check(shape, expected):
    """校验重建实体是否为单个有效实体，并核对体积、表面积（绝对 1e-5 或相对 1e-8）及质心（< 1e-6 mm）。"""
    solids = TopExp_Explorer(shape,TopAbs_SOLID)
    require(solids.More() and BRepCheck_Analyzer(shape).IsValid(),'Invalid solid')
    solids.Next()
    require(not solids.More(),'Expected one solid')
    vol, area = GProp_GProps(), GProp_GProps()
    BRepGProp.VolumeProperties_s(shape,vol)
    BRepGProp.SurfaceProperties_s(shape,area)
    # 体积/面积使用“绝对 1e-5 或相对 1e-8”阈值，兼容大体积自由曲面在 STEP 文本写出回读时的浮点舍入。
    vol_tol = max(1e-5, abs(expected['signed_volume_mm3']) * 1e-8)
    area_tol = max(1e-5, abs(expected['surface_area_mm2']) * 1e-8)
    require(abs(vol.Mass()-expected['signed_volume_mm3']) < vol_tol, 'Volume mismatch')
    require(abs(area.Mass()-expected['surface_area_mm2']) < area_tol, 'Area mismatch')
    require(math.dist(vol.CentreOfMass().Coord(),expected['volume_centroid_mm'])<1e-6,'Centroid mismatch')
    return vol.Mass(),area.Mass()


def rebuild(source, output):
    """从 JSON 重建实体、校验内存几何、导出 STEP 并重新读回再次校验，全部通过后写入目标路径。"""
    require(output.suffix.lower() in ('.step','.stp'), 'Specify a STEP output')
    data = json.loads(source.read_text(encoding='utf-8-sig'))
    require(output.name.casefold()!=data['source']['filename'].casefold(),'Use a distinct output name')
    shape = build(data)
    check(shape,data['overall'])
    with tempfile.TemporaryDirectory(prefix='cdcy-rebuild-') as tmp:
        path = Path(tmp)/'part.step'
        writer = STEPControl_Writer()
        require(writer.Transfer(shape,STEPControl_AsIs)==IFSelect_RetDone,'STEP transfer failed')
        require(writer.Write(str(path))==IFSelect_RetDone,'STEP export failed')
        reader = STEPControl_Reader()
        require(reader.ReadFile(str(path))==IFSelect_RetDone and reader.TransferRoots()==1,'STEP import failed')
        volume,area = check(reader.OneShape(),data['overall'])
        output.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,output)
        print(f'{output}: volume {volume:.9f} mm3, area {area:.9f} mm2')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    rebuild(args.source,args.output)
