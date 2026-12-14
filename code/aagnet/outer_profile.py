"""等厚解析板件完整外轮廓（outer_profile）识别模块。

职责：
- 识别由一对面积严格占优的平行端面（上/下盖面）及垂直贯穿全厚的平面/圆柱侧壁构成的等厚板件外轮廓；
- 区分外环（OuterWire）与内孔环（InnerWire），仅将外环对应的全部侧壁归并为 outer_profile，
  避免外轮廓上的凹圆弧被误判为内孔，同时将内部通孔留给孔校验流程。

输入：
- data (dict): STEP 提取的几何与拓扑字典。
- shape (TopoDS_Shape): 单一有效的 OCCT 实体。
- excluded (set[int] | iterable[int]): 已被其他已验证特征占用的面 ID 集合。

输出：
- tuple[dict | None, dict]:
  - 成功时返回 (outer_profile 候选字典, {'accepted': True})；
  - 不满足等厚板件条件或存在归属冲突时返回 (None, {'accepted': False, 'reason': ...})。
"""
from collections import Counter
from math import isclose

from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.TopAbs import TopAbs_EDGE, TopAbs_WIRE
from OCP.TopoDS import TopoDS

from aagnet.edge_finishing import GeometryIndex
from aagnet.prismatic import normal
from extract_step import mapped
from step_features import close, dot, norm, sub


def _ends(index):
    """寻找板件唯一占优的一对平行等面积上/下盖面并计算板厚。

    为什么要求“唯一占优”：
    - 正方体或六面等面积块没有唯一主厚度方向，强行选轴会导致外轮廓归属不确定，因此面积第三大的面
      不能与前两面相等。

    参数：
        index (GeometryIndex): 当前零件的几何索引对象。
    返回值：
        tuple[int, int, list[float], float]: (上盖面 ID, 下盖面 ID, 规范化厚度轴向单位向量, 板厚 mm)。
    前置假设：
        index.data['overall']['signed_volume_mm3'] 为有效正体积。
    """
    faces = sorted(index.records, key=lambda i: -index.records[i]['area_mm2'])
    if len(faces) < 3:
        raise ValueError('Missing plate faces')
    a, b, third = faces[:3]
    fa, fb = index.records[a], index.records[b]
    if (fa['surface_type'] != 'Plane' or fb['surface_type'] != 'Plane'
            or not close(fa['area_mm2'], fb['area_mm2'])
            or close(fb['area_mm2'], index.records[third]['area_mm2'])):
        raise ValueError('No unique pair of dominant equal-area planes')
    axis = normal(index, a)
    # 上下盖面的外法向必须严格反向（夹角 180°）
    if dot(axis, normal(index, b)) > -1 + 1e-9:
        raise ValueError('Cap normals are not opposite')
    # 统一将轴向主分量对齐为正方向，确保上下盖面顺序与厚度方向在重复运行中确定一致
    if axis[max(range(3), key=lambda k: abs(axis[k]))] < 0:
        a, b = b, a
        axis = normal(index, a)
    thickness = dot(sub(index.records[a]['centroid_mm'], index.records[b]['centroid_mm']), axis)
    # 体积守恒校验：等厚拉伸体的体积必须严格等于“盖面净面积 × 两盖面间距”，排除台阶、倒角或变厚特征
    if thickness <= 1e-5 or not isclose(
            thickness * fa['area_mm2'], index.data['overall']['signed_volume_mm3'],
            rel_tol=1e-7, abs_tol=1e-6):
        raise ValueError('Cap area times separation disagrees with volume')
    return a, b, axis, thickness


def _loops(index, edges, cap):
    """独立提取指定盖面上的所有线环（外环与各内孔环）及其有序的“侧壁面 -> 边界边”映射。

    OCCT 拓扑注意事项：
    - 使用 BRepTools.OuterWire_s(face) 精确识别外轮廓环，并用 wire.IsSame(outer) 区分外环与内环；
    - 使用 BRepTools_WireExplorer(wire, face) 按拓扑首尾相连顺序遍历环上的边，保证输出的外轮廓段有序。

    参数：
        index (GeometryIndex): 几何索引对象。
        edges (TopTools_IndexedMapOfShape): 实体全部边的 OCCT 索引映射表。
        cap (int): 盖面（上端面或下端面）的几何面 ID。
    返回值：
        dict[tuple[str, frozenset[int]], dict[int, int]]:
            键为 ('outer' | 'inner', 该环关联的侧壁面 ID 不可变集合)，
            值为有序字典 {侧壁面 ID: 盖面边界边 ID}。
    前置假设：
        cap 为流形实体上的有效平面，且每条环边仅与盖面和唯一一个侧壁共享。
    """
    face = index.faces[cap]
    outer = BRepTools.OuterWire_s(face)
    wires = mapped(face, TopAbs_WIRE)
    loops = {}
    for n in range(1, wires.Extent() + 1):
        wire = TopoDS.Wire_s(wires.FindKey(n))
        explorer = BRepTools_WireExplorer(wire, face)
        pairs = {}
        while explorer.More():
            eid = edges.FindIndex(explorer.Current())
            adj = set(index.edges[eid]['face_ids']) - {cap}
            if len(adj) != 1:
                raise ValueError('Non-manifold rim')
            wall = adj.pop()
            # 同一侧壁在同一个环上只允许出现一条边界边，排除局部缺口或被切碎的复杂边界
            if wall in pairs:
                raise ValueError('Multiple rim segments on a single wall')
            pairs[wall] = eid
            explorer.Next()
        key = ('outer' if wire.IsSame(outer) else 'inner', frozenset(pairs))
        # 核对遍历出的有效边数与 Wire 中实际边数一致，防止退化边或重复环混入
        if not pairs or len(pairs) != mapped(wire, TopAbs_EDGE).Extent() or key in loops:
            raise ValueError('Incomplete or repeated cap wire')
        loops[key] = pairs
    if sum(k[0] == 'outer' for k in loops) != 1:
        raise ValueError('Expected a single exterior wire')
    return loops


def _check_wall(index, wall, top, bottom, axis, thickness):
    """校验单个侧壁是否为沿板厚方向完整直拉的平面或圆柱壁。

    OCCT 周期面注意事项：
    - 完整 360° 圆柱面在 OCCT 中是周期面（u ∈ [0, 2π]），其纵向导轨只包含一条共享接缝边（seam edge），
      而非普通平面的两条侧边；因此对 Cylinder 允许 len(rails) == 1。

    参数：
        index (GeometryIndex): 几何索引对象。
        wall (int): 待校验的侧壁面 ID。
        top (int): 侧壁与上盖面相交的边界边 ID。
        bottom (int): 侧壁与下盖面相交的边界边 ID。
        axis (list[float]): 规范化的板厚方向单位向量。
        thickness (float): 板厚（mm）。
    返回值：
        None: 校验通过时返回，否则抛出 ValueError。
    前置假设：
        top 与 bottom 分别是 wall 在上下盖面上的对应环边。
    """
    face = index.records[wall]
    a, b = index.edges[top], index.edges[bottom]
    kind = face['surface_type']
    # 仅支持平行于厚度轴的直平面（对应直线边）或直圆柱面（对应圆弧/整圆边）
    if kind == 'Plane' and abs(dot(normal(index, wall), axis)) < 1e-8:
        expected = 'Line'
    elif kind == 'Cylinder' and abs(dot(face['geometry']['axis_direction'], axis)) > 1-1e-9:
        expected = 'Circle'
    else:
        raise ValueError('Non-axial or unsupported side surface')
    if (a['curve_type'] != expected or b['curve_type'] != expected
            or not close(a['length_mm'], b['length_mm'])
            or not close(face['area_mm2'], thickness * a['length_mm'])):
        raise ValueError('Wall area or edge types do not match the sweep')
    # 将上边沿 -axis 平移一个板厚，验证与下边逐点重合（兼容上下边参数化方向相反的情况）
    delta = [v * thickness for v in axis]
    upper = [sub(p, delta) for p in index.points(top)]
    lower = index.points(bottom)
    if not any(all(norm(sub(p, q)) <= 1e-5 for p, q in zip(upper, order))
               for order in (lower, lower[::-1])):
        raise ValueError('Opposing rim edges do not coincide after translation')
    rails = set(face['edge_ids']) - {top, bottom}
    # 周期圆柱面（如整圆通孔壁或整圆外轮廓）仅有一条闭合接缝边，而非两条独立侧边
    if len(rails) != 2 and not (kind == 'Cylinder' and len(rails) == 1):
        raise ValueError('Additional trimming on wall')
    # 每条纵向导轨边必须是全厚度的轴向直线，防止侧壁中途被孔、槽或台阶截断
    for eid in rails:
        edge = index.edges[eid]
        pts = index.points(eid)
        if (edge['curve_type'] != 'Line' or not close(edge['length_mm'], thickness)
                or not close(abs(dot(sub(pts[-1], pts[0]), axis)), thickness)):
            raise ValueError('Expected full thickness axial rails')


def discover(data, shape, excluded):
    """在单一有效实体上识别等厚板件的完整外轮廓特征。

    任何侧壁不满足全厚直拉条件，或盖面/外轮廓壁已被其他已验证特征占用时，均保守弃权。

    参数：
        data (dict): STEP 提取的几何与拓扑字典。
        shape (TopoDS_Shape): 单一有效的 OCCT 实体。
        excluded (set[int]): 已被前置规则占用的面 ID 集合。
    返回值：
        tuple[dict | None, dict]:
            - 候选外轮廓特征字典（含 face_ids、context_face_ids、geometry）或 None；
            - 状态检查字典（{'accepted': True} 或 {'accepted': False, 'reason': ...}）。
    前置假设：
        调用方已确认 shape 为单一有效实体且具有正有符号体积。
    """
    index = GeometryIndex(data, shape)
    try:
        a, b, axis, thickness = _ends(index)
        edges = mapped(shape, TopAbs_EDGE)
        upper, lower = (_loops(index, edges, cap) for cap in (a, b))
        # 上下盖面的外环及所有内孔环必须在环类型与侧壁集合上完全一一对应
        if upper.keys() != lower.keys():
            raise ValueError('Cap wires disagree on wall membership')
        # 除上下盖面外，零件的每一个其余面都必须属于且仅属于一个环，确保不存在未贯穿的盲腔/凸台
        ownership = Counter(w for loop in upper.values() for w in loop)
        if ownership != Counter(set(index.records) - {a, b}):
            raise ValueError('Walls must span both caps and belong to exactly one loop')
        outer = next(loop for (role, _), loop in upper.items() if role == 'outer')
        if (set(outer) | {a, b}) & excluded:
            raise ValueError('Existing verified feature owns a cap or an exterior wall')
        for key, loop in upper.items():
            for wall, edge in loop.items():
                _check_wall(index, wall, edge, lower[key][wall], axis, thickness)
    except ValueError as exc:
        return None, {'accepted': False, 'reason': str(exc)}

    geometry = {
        'thickness_mm': thickness, 'axis_direction': axis,
        'perimeter_mm': sum(index.edges[e]['length_mm'] for e in outer.values()),
        'ordered_wall_face_ids': list(outer), 'ordered_rim_edge_ids': list(outer.values()),
        'rim_face_id': a, 'inner_loop_count': len(upper)-1,
        'segment_counts': dict(Counter(index.edges[e]['curve_type'] for e in outer.values())),
        'dimensions_source': 'computed_from_geometry',
        'scope': 'Exterior boundary of a uniform plate; machining intent is unspecified.'}
    return {'face_ids': sorted(outer), 'context_face_ids': [a, b],
            'geometry': geometry}, {'accepted': True}
