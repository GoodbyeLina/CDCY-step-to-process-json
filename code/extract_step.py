"""STEP 几何、完整 B-Rep 拓扑与语义 PMI 提取模块。

职责：
1. 使用 OCCT (OCP) XDE 读取 STEP 模型，统一换算为毫米（mm）单位。
2. 提取整体包围盒、体积、面积、质心，以及可供 1:1 反向重建 STEP 的完整 B-Rep 数据：
   - 顶点坐标与容差（vertices）
   - 边的起止顶点、参数范围、3D 曲线几何（含解析曲线与 B-Spline/Bezier 曲线）
   - 面的解析曲面坐标架或自由曲面参数、有序内外环 wires 及必要的 2D UV 参数曲线 pcurve
   - 实体/壳拓扑层级（topology）
3. 提取 STEP 中自带的语义 PMI（尺寸、形位公差、基准）并按共享拓扑关联到面；绝不从几何反推设计公差。
4. 可选接入 Analysis Situs 候选面、人工确认记录（.review.json）及生产级特征组合规则。
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool, BRep_Builder
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_AsciiString, TCollection_ExtendedString
from OCP.TDF import TDF_LabelSequence, TDF_Tool, TDF_AttributeIterator
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import (TopAbs_FACE, TopAbs_EDGE, TopAbs_VERTEX,
                        TopAbs_WIRE, TopAbs_SHELL, TopAbs_SOLID,
                        TopAbs_FORWARD, TopAbs_REVERSED)
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Vertex
from OCP.TopTools import TopTools_IndexedMapOfShape
from OCP.XCAFDoc import (XCAFDoc_DocumentTool, XCAFDoc_Dimension,
                         XCAFDoc_GeomTolerance, XCAFDoc_Datum, XCAFDoc_DimTolTool)


def xyz(point):
    """将 OCCT 三维点或方向向量转换为 [x, y, z] 浮点列表。"""
    return [point.X(), point.Y(), point.Z()]


def xy(point):
    """将 OCCT 二维 UV 点或方向转换为 [u, v] 浮点列表。"""
    return [point.X(), point.Y()]


def _serialize_ax3_frame(pos):
    """序列化解析曲面的局部坐标架辅助信息（X 轴方向及是否右手系）。

    配合已有的原点与主轴方向（Z 轴），即可在重建时精确还原 gp_Ax3，
    保证曲面的 (u, v) 参数化起点与原 STEP 完全一致。
    """
    return {"x_direction": xyz(pos.XDirection()), "direct": bool(pos.Direct())}


def _serialize_bspline_surface(bs):
    """完整序列化 B-Spline 自由曲面（阶数、周期性、有理权重、节点向量、重数与控制点网格）。"""
    nu, nv = bs.NbUPoles(), bs.NbVPoles()
    data = {
        "u_degree": bs.UDegree(),
        "v_degree": bs.VDegree(),
        "u_periodic": bool(bs.IsUPeriodic()),
        "v_periodic": bool(bs.IsVPeriodic()),
        "u_rational": bool(bs.IsURational()),
        "v_rational": bool(bs.IsVRational()),
        "u_knots": [bs.UKnot(i) for i in range(1, bs.NbUKnots() + 1)],
        "u_multiplicities": [bs.UMultiplicity(i) for i in range(1, bs.NbUKnots() + 1)],
        "v_knots": [bs.VKnot(i) for i in range(1, bs.NbVKnots() + 1)],
        "v_multiplicities": [bs.VMultiplicity(i) for i in range(1, bs.NbVKnots() + 1)],
        "poles": [[xyz(bs.Pole(u, v)) for v in range(1, nv + 1)] for u in range(1, nu + 1)],
    }
    if data["u_rational"] or data["v_rational"]:
        data["weights"] = [[bs.Weight(u, v) for v in range(1, nv + 1)] for u in range(1, nu + 1)]
    return data


def _serialize_curve3d(curve, curve_type):
    """序列化边的 3D 曲线数学方程，供下游消费或 B-Rep 精确重建。"""
    if curve_type == "Line":
        line = curve.Line()
        return {"point_mm": xyz(line.Location()), "direction": xyz(line.Direction())}
    if curve_type == "Circle":
        c = curve.Circle()
        # x_direction 决定圆弧参数 t=0 的起始方向，缺失会导致圆弧位置旋转错位。
        return {"center_mm": xyz(c.Location()), "axis_direction": xyz(c.Axis().Direction()),
                "x_direction": xyz(c.XAxis().Direction()), "radius_mm": c.Radius()}
    if curve_type == "Ellipse":
        e = curve.Ellipse()
        return {"center_mm": xyz(e.Location()), "axis_direction": xyz(e.Axis().Direction()),
                "x_direction": xyz(e.XAxis().Direction()),
                "major_radius_mm": e.MajorRadius(), "minor_radius_mm": e.MinorRadius()}
    if curve_type == "BSplineCurve":
        bs = curve.BSpline()
        n = bs.NbPoles()
        data = {
            "degree": bs.Degree(),
            "periodic": bool(bs.IsPeriodic()),
            "rational": bool(bs.IsRational()),
            "knots": [bs.Knot(i) for i in range(1, bs.NbKnots() + 1)],
            "multiplicities": [bs.Multiplicity(i) for i in range(1, bs.NbKnots() + 1)],
            "poles": [xyz(bs.Pole(i)) for i in range(1, n + 1)],
        }
        if data["rational"]:
            data["weights"] = [bs.Weight(i) for i in range(1, n + 1)]
        return data
    if curve_type == "BezierCurve":
        bz = curve.Bezier()
        n = bz.NbPoles()
        data = {"degree": bz.Degree(), "rational": bool(bz.IsRational()),
                "poles": [xyz(bz.Pole(i)) for i in range(1, n + 1)]}
        if data["rational"]:
            data["weights"] = [bz.Weight(i) for i in range(1, n + 1)]
        return data
    return {}


def _serialize_curve2d(c2):
    """序列化边在曲面 UV 参数空间中的 2D 曲线（pcurve）。

    主要用于退化边（如圆锥尖端无 3D 曲线）、周期面接缝边及自由曲面边界，
    避免重建时重新投影造成 2pi 周期错位或 B-Spline 拟合误差。
    """
    ctype = c2.GetType().name.replace("GeomAbs_", "")
    out = {"curve_type": ctype, "parameter_bounds": [c2.FirstParameter(), c2.LastParameter()]}
    if ctype == "Line":
        line = c2.Line()
        out.update(point_uv=xy(line.Location()), direction_uv=xy(line.Direction()))
    elif ctype == "Circle":
        c = c2.Circle()
        out.update(center_uv=xy(c.Location()), x_direction_uv=xy(c.XAxis().Direction()),
                   y_direction_uv=xy(c.YAxis().Direction()), radius=c.Radius())
    elif ctype == "Ellipse":
        e = c2.Ellipse()
        out.update(center_uv=xy(e.Location()), x_direction_uv=xy(e.XAxis().Direction()),
                   y_direction_uv=xy(e.YAxis().Direction()),
                   major_radius=e.MajorRadius(), minor_radius=e.MinorRadius())
    elif ctype == "BSplineCurve":
        bs = c2.BSpline()
        n = bs.NbPoles()
        out.update(
            degree=bs.Degree(), periodic=bool(bs.IsPeriodic()), rational=bool(bs.IsRational()),
            knots=[bs.Knot(i) for i in range(1, bs.NbKnots() + 1)],
            multiplicities=[bs.Multiplicity(i) for i in range(1, bs.NbKnots() + 1)],
            poles=[xy(bs.Pole(i)) for i in range(1, n + 1)],
        )
        if out["rational"]:
            out["weights"] = [bs.Weight(i) for i in range(1, n + 1)]
    elif ctype == "BezierCurve":
        bz = c2.Bezier()
        n = bz.NbPoles()
        out.update(degree=bz.Degree(), rational=bool(bz.IsRational()),
                   poles=[xy(bz.Pole(i)) for i in range(1, n + 1)])
        if out["rational"]:
            out["weights"] = [bz.Weight(i) for i in range(1, n + 1)]
    return out


def _extract_wires(face, edge_map, force_pcurves=False):
    """提取单个面的有序外环与内环（wires）。

    关键拓扑约定：
    1. 统一在 FORWARD 朝向的面上提取环，重建时先按 FORWARD 建面，最后再按 face.orientation 翻转。
    2. 外环排在首位（is_outer=True），其余为内环（如孔口）。
    3. 边朝向使用 e.Orientation() 而非 WireExplorer.Orientation()：
       因为 WireExplorer 对单边闭合整圆（起止点重合）可能返回默认的 FORWARD，丢失真实 REVERSED 朝向；
       而 e.Orientation() 已包含所属 wire 的朝向，重建时直接将 wire 以 FORWARD 加入 face 即可。
    4. 若面为自由曲面，或包含退化边/接缝边，则保留该面所有边的 2D pcurve，保证 UV 环严格闭合。
    """
    ff = TopoDS.Face_s(face.Oriented(TopAbs_FORWARD))
    outer = BRepTools.OuterWire_s(ff)
    raw_wires = []
    wex = TopExp_Explorer(ff, TopAbs_WIRE)
    while wex.More():
        w = TopoDS.Wire_s(wex.Current())
        raw_wires.append((w.IsSame(outer), w))
        wex.Next()
    # 外环排第一，内环随后。
    raw_wires.sort(key=lambda item: not item[0])
    wires = []
    need_all_pcurves = bool(force_pcurves)
    if not need_all_pcurves:
        for _, wire in raw_wires:
            exp = BRepTools_WireExplorer(wire, ff)
            while exp.More():
                e = exp.Current()
                if BRep_Tool.Degenerated_s(e) or BRep_Tool.IsClosed_s(e, ff):
                    need_all_pcurves = True
                    break
                exp.Next()
            if need_all_pcurves:
                break
    for is_outer, wire in raw_wires:
        entries = []
        exp = BRepTools_WireExplorer(wire, ff)
        while exp.More():
            e = exp.Current()
            eid = edge_map.FindIndex(e)
            orient = e.Orientation()
            e_oriented = TopoDS.Edge_s(e.Oriented(orient))
            item = {"edge_id": eid, "orientation": orient.name}
            if need_all_pcurves or BRep_Tool.Degenerated_s(e) or BRep_Tool.IsClosed_s(e, ff):
                item["pcurve"] = _serialize_curve2d(BRepAdaptor_Curve2d(e_oriented, ff))
            entries.append(item)
            exp.Next()
        wires.append({"is_outer": bool(is_outer), "orientation": wire.Orientation().name, "edges": entries})
    return wires


def _extract_topology(shape, face_map):
    """提取 Solid -> Shell -> Face ID 的实体层级拓扑关系，供多壳/多实体精确组装。"""
    solids = []
    sex = TopExp_Explorer(shape, TopAbs_SOLID)
    while sex.More():
        solid = TopoDS.Solid_s(sex.Current())
        shells = []
        shex = TopExp_Explorer(solid, TopAbs_SHELL)
        while shex.More():
            shell = TopoDS.Shell_s(shex.Current())
            fids = []
            fex = TopExp_Explorer(shell, TopAbs_FACE)
            while fex.More():
                fids.append(face_map.FindIndex(fex.Current()))
                fex.Next()
            shells.append({"orientation": shell.Orientation().name, "face_ids": fids})
            shex.Next()
        solids.append({"orientation": solid.Orientation().name, "shells": shells})
        sex.Next()
    return {"solids": solids}


def mapped(shape, kind):
    """按 OCCT 索引表收集指定类型的唯一子拓扑（1-based 编号）。"""
    result = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, kind, result)
    return result


def bounds(shape):
    """计算精确轴对齐包围盒（min/max/size，单位 mm）。"""
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    if box.IsVoid() or box.IsOpen():
        return None
    values = box.Get()
    return {"min": list(values[:3]), "max": list(values[3:]),
            "size": [values[i + 3] - values[i] for i in range(3)]}


def label_id(label):
    """将 XDE 文档标签转换为可读的条目路径字符串（如 '0:1:1:1'）。"""
    value = TCollection_AsciiString()
    TDF_Tool.Entry_s(label, value)
    return value.ToCString()


def string_value(value):
    """安全读取 OCCT 扩展/ASCII 字符串，空句柄返回 None。"""
    return None if value is None else value.ToCString()


def refs(label):
    """读取 PMI 标签关联的第一/第二目标几何标签列表。"""
    first, second = TDF_LabelSequence(), TDF_LabelSequence()
    XCAFDoc_DimTolTool.GetRefShapeLabel_s(label, first, second)
    return {"first": [label_id(first.Value(i)) for i in range(1, first.Length()+1)],
            "second": [label_id(second.Value(i)) for i in range(1, second.Length()+1)]}


def read_pmi(filename, with_shape=False):
    """使用 STEPCAF/XDE 读取 STEP 几何与语义 PMI，并通过共享拓扑将 PMI 关联到面编号。"""
    reader = STEPCAFControl_Reader()
    reader.SetGDTMode(True)
    if reader.ReadFile(str(filename)) != IFSelect_RetDone:
        raise ValueError("XDE could not read STEP")
    reader.ChangeReader().SetSystemLengthUnit(1.0)
    doc = TDocStd_Document(TCollection_ExtendedString("BinXCAF"))
    if not reader.Transfer(doc):
        raise ValueError("XDE transfer failed")
    tool = XCAFDoc_DocumentTool.DimTolTool_s(doc.Main())
    shapes = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    roots = TDF_LabelSequence()
    shapes.GetFreeShapes(roots)
    if roots.Length() == 0:
        raise ValueError("XDE contains no shapes")
    if roots.Length() == 1:
        shape = shapes.GetShape_s(roots.Value(1))
    else:
        shape = TopoDS_Compound()
        builder = BRep_Builder()
        builder.MakeCompound(shape)
        for i in range(1, roots.Length()+1):
            builder.Add(shape, shapes.GetShape_s(roots.Value(i)))
    face_map = mapped(shape, TopAbs_FACE)
    edge_map = mapped(shape, TopAbs_EDGE)
    edge_owners = {}
    for fid in range(1, face_map.Extent()+1):
        face_edges = mapped(face_map.FindKey(fid), TopAbs_EDGE)
        for ei in range(1, face_edges.Extent()+1):
            edge_owners.setdefault(edge_map.FindIndex(face_edges.FindKey(ei)), set()).add(fid)
    result = {"status": "not_found_by_xde", "dimensions": [],
              "geometric_tolerances": [], "datums": [], "legacy_dimtol_labels": [],
              "association_namespace": "XDE labels linked by shared topology to geometry face_ids",
              "notes": ["Missing semantic PMI cannot be reconstructed from nominal geometry.",
                        "Graphical annotations and external drawings are not decoded."]}
    for getter, cls, key in [
        (tool.GetDimensionLabels, XCAFDoc_Dimension, "dimensions"),
        (tool.GetGeomToleranceLabels, XCAFDoc_GeomTolerance, "geometric_tolerances"),
        (tool.GetDatumLabels, XCAFDoc_Datum, "datums"),
    ]:
        labels = TDF_LabelSequence()
        getter(labels)
        for i in range(1, labels.Length()+1):
            label = labels.Value(i)
            attributes = TDF_AttributeIterator(label)
            attribute = None
            while attributes.More():
                candidate = attributes.Value()
                if isinstance(candidate, cls):
                    attribute = candidate
                    break
                attributes.Next()
            if attribute is None:
                raise ValueError(f"Missing PMI attribute at {label_id(label)}")
            obj = attribute.GetObject()
            item = {"label": label_id(label), "source": "STEP_semantic_PMI",
                    "shape_labels": refs(label)}
            first, second = TDF_LabelSequence(), TDF_LabelSequence()
            tool.GetRefShapeLabel_s(label, first, second)
            item["targets"] = []
            for role, targets in (("first", first), ("second", second)):
                for j in range(1, targets.Length()+1):
                    target = targets.Value(j)
                    target_shape = shapes.GetShape_s(target)
                    ids = []
                    missing = 0
                    if not target_shape.IsNull():
                        target_faces = mapped(target_shape, TopAbs_FACE)
                        for k in range(1, target_faces.Extent()+1):
                            fid = face_map.FindIndex(target_faces.FindKey(k))
                            if fid:
                                ids.append(fid)
                            else:
                                missing += 1
                        if not target_faces.Extent():
                            target_edges = mapped(target_shape, TopAbs_EDGE)
                            for k in range(1, target_edges.Extent()+1):
                                eid = edge_map.FindIndex(target_edges.FindKey(k))
                                if eid:
                                    ids.extend(edge_owners[eid])
                                else:
                                    missing += 1
                    item["targets"].append({"role": role, "label": label_id(target),
                                            "face_ids": sorted(set(ids)),
                                            "target_shape_type": None if target_shape.IsNull() else target_shape.ShapeType().name,
                                            "status": "mapped_by_shared_topology" if ids and not missing else "unresolved_or_partial",
                                            "unmapped_face_count": missing})
            if key == "dimensions":
                vals = obj.GetValues()
                item.update(type=str(obj.GetType()),
                            values=[] if vals is None else list(vals),
                            plus_minus=None, limits=None,
                            semantic_name=string_value(obj.GetSemanticName()))
                if obj.IsDimWithPlusMinusTolerance():
                    item["plus_minus"] = {"lower_tolerance": obj.GetLowerTolValue(),
                                          "upper_tolerance": obj.GetUpperTolValue()}
                if obj.IsDimWithRange():
                    item["limits"] = {"lower": obj.GetLowerBound(), "upper": obj.GetUpperBound()}
                item["has_class_of_tolerance"] = obj.IsDimWithClassOfTolerance()
                item["qualifier"] = str(obj.GetQualifier()) if obj.HasQualifier() else None
            elif key == "geometric_tolerances":
                datums = TDF_LabelSequence()
                tool.GetDatumWithObjectOfTolerLabels_s(label, datums)
                modifiers = obj.GetModifiers()
                item.update(type=str(obj.GetType()), value=obj.GetValue(),
                            value_type=str(obj.GetTypeOfValue()),
                            material_requirement=str(obj.GetMaterialRequirementModifier()),
                            zone_modifier=str(obj.GetZoneModifier()),
                            zone_modifier_value=obj.GetValueOfZoneModifier(),
                            modifiers=[str(modifier) for modifier in modifiers],
                            datum_labels=[label_id(datums.Value(j)) for j in range(1, datums.Length()+1)])
            else:
                item.update(name=string_value(obj.GetName()), position=obj.GetPosition(),
                            semantic_name=string_value(obj.GetSemanticName()))
            result[key].append(item)
    legacy = TDF_LabelSequence()
    tool.GetDimTolLabels(legacy)
    result["legacy_dimtol_labels"] = [label_id(legacy.Value(i)) for i in range(1, legacy.Length()+1)]
    if any(result[k] for k in ("dimensions", "geometric_tolerances", "datums", "legacy_dimtol_labels")):
        result["status"] = "semantic_pmi_present"
    result["design_tolerances"] = None if result["status"] == "not_found_by_xde" else "see_records"
    result["coverage"] = "core_values_and_label_associations; advanced PMI modifiers may require additional decoding"
    return (result, shape) if with_shape else result


def extract(filename, analysis_situs_result=None, review_file=None, auto_review=True, production_rules=False):
    """提取单个 STEP 文件的几何、完整 B-Rep 拓扑、PMI 及（可选）加工特征。

    参数：
    - filename: 输入 STEP 文件路径（只读，不修改原文件）。
    - analysis_situs_result: 可选 Analysis Situs 输出的 result.json 路径，提供后启用特征映射与分组。
    - review_file: 可选人工确认记录（.review.json）；为 None 且 auto_review=True 时自动查找同名记录。
    - production_rules: 是否在人工确认后追加执行生产级组合孔与倒角规则。
    """
    source = Path(filename).resolve()
    # 复制到纯 ASCII 临时路径供 OCCT 读取，避免 Windows 中文路径兼容性问题。
    with tempfile.TemporaryDirectory(prefix="cdcy-geometry-") as scratch:
        local = Path(scratch) / "input.step"
        shutil.copyfile(source, local)
        pmi, shape = read_pmi(local, with_shape=True)
        if shape.IsNull():
            raise ValueError("Empty geometry")
        # 1. 建立全局 1-based 拓扑索引表（面、边、顶点）。
        faces, edges, vertices = (mapped(shape, k) for k in (TopAbs_FACE, TopAbs_EDGE, TopAbs_VERTEX))
        edge_faces = {i: [] for i in range(1, edges.Extent()+1)}
        face_records = []
        # 2. 逐面提取曲面参数、面积/质心/包围盒及有序内外环 wires。
        for i in range(1, faces.Extent()+1):
            face = TopoDS.Face_s(faces.FindKey(i))
            surf = BRepAdaptor_Surface(face, True)
            kind = surf.GetType().name.replace("GeomAbs_", "")
            props = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, props)
            face_edges = mapped(face, TopAbs_EDGE)
            ids = sorted({edges.FindIndex(face_edges.FindKey(j)) for j in range(1, face_edges.Extent()+1)})
            for edge_id in ids:
                edge_faces[edge_id].append(i)
            rec = {"id": i, "surface_type": kind, "orientation": face.Orientation().name,
                   "area_mm2": props.Mass(), "centroid_mm": xyz(props.CentreOfMass()),
                   "bbox_mm": bounds(face), "edge_ids": ids,
                   "wires": _extract_wires(face, edges, force_pcurves=kind in ("BSplineSurface", "BezierSurface")),
                   "kernel_tolerance_mm": BRep_Tool.Tolerance_s(face),
                   "geometry": {}, "pmi_refs": []}
            geo = rec["geometry"]
            if kind == "Plane":
                plane = surf.Plane()
                geo.update(point_mm=xyz(plane.Location()), surface_normal=xyz(plane.Axis().Direction()),
                           **_serialize_ax3_frame(plane.Position()))
            elif kind == "Cylinder":
                cyl = surf.Cylinder()
                v0, v1 = surf.FirstVParameter(), surf.LastVParameter()
                origin, direction = xyz(cyl.Location()), xyz(cyl.Axis().Direction())
                geo.update(radius_mm=cyl.Radius(), diameter_mm=2*cyl.Radius(),
                           axis_point_mm=origin, axis_direction=direction,
                           **_serialize_ax3_frame(cyl.Position()),
                           axial_parameter_bounds_mm=[v0, v1], axial_span_mm=v1-v0,
                           axial_endpoints_mm=[[origin[j]+v*direction[j] for j in range(3)] for v in (v0,v1)],
                           note="Trimmed face axial span; not a verified hole machining depth.")
            elif kind == "Cone":
                cone = surf.Cone()
                geo.update(reference_radius_mm=cone.RefRadius(), semi_angle_rad=cone.SemiAngle(),
                           axis_point_mm=xyz(cone.Location()), axis_direction=xyz(cone.Axis().Direction()),
                           **_serialize_ax3_frame(cone.Position()))
            elif kind == "Sphere":
                sphere = surf.Sphere()
                geo.update(center_mm=xyz(sphere.Location()), radius_mm=sphere.Radius(),
                           axis_direction=xyz(sphere.Position().Direction()),
                           **_serialize_ax3_frame(sphere.Position()))
            elif kind == "Torus":
                torus = surf.Torus()
                geo.update(center_mm=xyz(torus.Location()), major_radius_mm=torus.MajorRadius(),
                           minor_radius_mm=torus.MinorRadius(), axis_direction=xyz(torus.Axis().Direction()),
                           **_serialize_ax3_frame(torus.Position()))
            elif kind == "BSplineSurface":
                geo.update(_serialize_bspline_surface(surf.BSpline()))
            elif kind == "BezierSurface":
                bz = surf.Bezier()
                nu, nv = bz.NbUPoles(), bz.NbVPoles()
                geo.update(u_degree=bz.UDegree(), v_degree=bz.VDegree(),
                           u_rational=bool(bz.IsURational()), v_rational=bool(bz.IsVRational()),
                           poles=[[xyz(bz.Pole(u, v)) for v in range(1, nv + 1)] for u in range(1, nu + 1)])
                if geo["u_rational"] or geo["v_rational"]:
                    geo["weights"] = [[bz.Weight(u, v) for v in range(1, nv + 1)] for u in range(1, nu + 1)]
            face_records.append(rec)
        # 3. 逐边提取起止顶点 ID、曲线参数区间与 3D 曲线几何（统一在 FORWARD 朝向下读取）。
        edge_records = []
        for i in range(1, edges.Extent()+1):
            edge = TopoDS.Edge_s(edges.FindKey(i))
            e_fwd = TopoDS.Edge_s(edge.Oriented(TopAbs_FORWARD))
            v1, v2 = TopoDS_Vertex(), TopoDS_Vertex()
            TopExp.Vertices_s(e_fwd, v1, v2)
            vids = [vertices.FindIndex(v1) if not v1.IsNull() else None,
                    vertices.FindIndex(v2) if not v2.IsNull() else None]
            props = GProp_GProps()
            BRepGProp.LinearProperties_s(edge, props)
            rec = {"id": i, "length_mm": props.Mass(), "face_ids": edge_faces[i],
                   "vertex_ids": vids,
                   "kernel_tolerance_mm": BRep_Tool.Tolerance_s(edge),
                   "degenerated": BRep_Tool.Degenerated_s(edge)}
            if not rec["degenerated"]:
                curve = BRepAdaptor_Curve(e_fwd)
                ctype = curve.GetType().name.replace("GeomAbs_", "")
                rec["curve_type"] = ctype
                rec["parameter_bounds"] = [curve.FirstParameter(), curve.LastParameter()]
                rec["curve"] = _serialize_curve3d(curve, ctype)
                if ctype == "Circle":
                    circle = curve.Circle()
                    rec.update(radius_mm=circle.Radius(), center_mm=xyz(circle.Location()),
                               axis_direction=xyz(circle.Axis().Direction()))
            edge_records.append(rec)
        for rec in face_records:
            rec["adjacent_face_ids"] = sorted({j for e in rec["edge_ids"] for j in edge_faces[e] if j != rec["id"]})
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, props)
        area = GProp_GProps()
        BRepGProp.SurfaceProperties_s(shape, area)
        result = {"schema": "cdcy.step-geometry.v2", "source": {"filename": source.name,
                  "sha256": hashlib.sha256(source.read_bytes()).hexdigest()},
                  "units": {"length": "mm", "area": "mm2", "volume": "mm3", "angle": "rad"},
                  "coordinate_system": "imported STEP model coordinates; not a machining setup",
                  "geometry_origin": "OCCT computed nominal geometry, not design dimension annotations",
                  "face_id_namespace": "OCCT 7.8 XDE import; PMI targets share this topology",
                  "shape_valid": BRepCheck_Analyzer(shape).IsValid(),
                  "overall": {"axis_aligned_bbox_mm": bounds(shape), "signed_volume_mm3": props.Mass(),
                              "surface_area_mm2": area.Mass(), "volume_centroid_mm": xyz(props.CentreOfMass()),
                              "face_count": faces.Extent(), "edge_count": edges.Extent(), "vertex_count": vertices.Extent()},
                  "faces": face_records, "edges": edge_records,
                  "vertices": [{"id": i, "point_mm": xyz(BRep_Tool.Pnt_s(TopoDS.Vertex_s(vertices.FindKey(i)))),
                                "kernel_tolerance_mm": BRep_Tool.Tolerance_s(TopoDS.Vertex_s(vertices.FindKey(i)))}
                               for i in range(1, vertices.Extent()+1)],
                  "topology": _extract_topology(shape, faces),
                  "pmi": pmi,
                  "limitations": ["Kernel tolerances are not manufacturing tolerances.",
                                  "Bounding boxes and face axial spans are not automatically machining dimensions.",
                                  "Assembly instances are imported as combined geometry; no BOM hierarchy is exported."]}
        # 4. 可选：结合 Analysis Situs 候选面进行特征分组、人工确认重放与生产规则组合。
        if analysis_situs_result is not None:
            from step_features import associate
            result["manufacturing"] = associate(result, shape, analysis_situs_result, include_candidates=production_rules)
            default_review = Path(__file__).resolve().parents[1]/'data/reviews'/(source.name+'.review.json')
            selected_review = Path(review_file) if review_file is not None else default_review
            if review_file is not None or (auto_review and selected_review.is_file()):
                from step_features import apply_reviews
                apply_reviews(result, shape, selected_review)
            if production_rules:
                from production_features import apply_rules
                apply_rules(result, shape)
        elif production_rules:
            raise ValueError('Production rules require --analysis-situs-result')
        elif review_file is not None:
            raise ValueError('Review application requires --analysis-situs-result')
        for record in pmi["dimensions"] + pmi["geometric_tolerances"] + pmi["datums"]:
            for target in record["targets"]:
                for fid in target["face_ids"]:
                    face_records[fid-1].setdefault("pmi_refs", []).append(record["label"])
        # Reject non-finite geometry rather than emitting invalid JSON.
        json.dumps(result, allow_nan=False)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--analysis-situs-result", type=Path,
                        help="Candidate JSON accompanied by exported model.brep and aag.json")
    parser.add_argument("--review", type=Path, help="Human confirmations; otherwise auto-load data/reviews/<input filename>.review.json")
    parser.add_argument("--no-auto-review", action="store_true", help="Only apply an explicitly specified --review")
    parser.add_argument("--production-rules", action="store_true", help="Run bore and chamfer rules after reviews")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1]/"work/runs/step-extraction/current/geometry.json")
    args = parser.parse_args()
    if args.output.resolve() == args.input.resolve():
        parser.error("Output must not overwrite the source STEP")
    data = extract(args.input, args.analysis_situs_result, args.review, auto_review=not args.no_auto_review,
                   production_rules=args.production_rules)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staging = args.output.with_suffix(args.output.suffix + ".tmp")
    staging.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    staging.replace(args.output)
    print(args.output)
