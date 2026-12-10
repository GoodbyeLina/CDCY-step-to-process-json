"""Extract measured geometry and source semantic PMI; never infer design tolerances."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool, BRep_Builder
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_AsciiString, TCollection_ExtendedString
from OCP.TDF import TDF_LabelSequence, TDF_Tool, TDF_AttributeIterator
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE, TopAbs_VERTEX
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS, TopoDS_Compound
from OCP.TopTools import TopTools_IndexedMapOfShape
from OCP.XCAFDoc import (XCAFDoc_DocumentTool, XCAFDoc_Dimension,
                         XCAFDoc_GeomTolerance, XCAFDoc_Datum, XCAFDoc_DimTolTool)


def xyz(point):
    return [point.X(), point.Y(), point.Z()]


def mapped(shape, kind):
    result = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, kind, result)
    return result


def bounds(shape):
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    if box.IsVoid() or box.IsOpen():
        return None
    values = box.Get()
    return {"min": list(values[:3]), "max": list(values[3:]),
            "size": [values[i + 3] - values[i] for i in range(3)]}


def label_id(label):
    value = TCollection_AsciiString()
    TDF_Tool.Entry_s(label, value)
    return value.ToCString()


def string_value(value):
    return None if value is None else value.ToCString()


def refs(label):
    first, second = TDF_LabelSequence(), TDF_LabelSequence()
    XCAFDoc_DimTolTool.GetRefShapeLabel_s(label, first, second)
    return {"first": [label_id(first.Value(i)) for i in range(1, first.Length()+1)],
            "second": [label_id(second.Value(i)) for i in range(1, second.Length()+1)]}


def read_pmi(filename, with_shape=False):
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


def extract(filename, analysis_situs_result=None, review_file=None, auto_review=True):
    source = Path(filename).resolve()
    # Keep all kernel IO on ASCII paths; source stays read-only.
    with tempfile.TemporaryDirectory(prefix="cdcy-geometry-") as scratch:
        local = Path(scratch) / "input.step"
        shutil.copyfile(source, local)
        pmi, shape = read_pmi(local, with_shape=True)
        if shape.IsNull():
            raise ValueError("Empty geometry")
        faces, edges, vertices = (mapped(shape, k) for k in (TopAbs_FACE, TopAbs_EDGE, TopAbs_VERTEX))
        edge_faces = {i: [] for i in range(1, edges.Extent()+1)}
        face_records = []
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
                   "kernel_tolerance_mm": BRep_Tool.Tolerance_s(face),
                   "geometry": {}, "pmi_refs": []}
            geo = rec["geometry"]
            if kind == "Plane":
                plane = surf.Plane()
                geo.update(point_mm=xyz(plane.Location()), surface_normal=xyz(plane.Axis().Direction()))
            elif kind == "Cylinder":
                cyl = surf.Cylinder()
                v0, v1 = surf.FirstVParameter(), surf.LastVParameter()
                origin, direction = xyz(cyl.Location()), xyz(cyl.Axis().Direction())
                geo.update(radius_mm=cyl.Radius(), diameter_mm=2*cyl.Radius(),
                           axis_point_mm=origin, axis_direction=direction,
                           axial_parameter_bounds_mm=[v0, v1], axial_span_mm=v1-v0,
                           axial_endpoints_mm=[[origin[j]+v*direction[j] for j in range(3)] for v in (v0,v1)],
                           note="Trimmed face axial span; not a verified hole machining depth.")
            elif kind == "Cone":
                cone = surf.Cone()
                geo.update(reference_radius_mm=cone.RefRadius(), semi_angle_rad=cone.SemiAngle(),
                           axis_point_mm=xyz(cone.Location()), axis_direction=xyz(cone.Axis().Direction()))
            elif kind == "Sphere":
                sphere = surf.Sphere()
                geo.update(center_mm=xyz(sphere.Location()), radius_mm=sphere.Radius())
            elif kind == "Torus":
                torus = surf.Torus()
                geo.update(center_mm=xyz(torus.Location()), major_radius_mm=torus.MajorRadius(),
                           minor_radius_mm=torus.MinorRadius(), axis_direction=xyz(torus.Axis().Direction()))
            face_records.append(rec)
        edge_records = []
        for i in range(1, edges.Extent()+1):
            edge = TopoDS.Edge_s(edges.FindKey(i))
            props = GProp_GProps()
            BRepGProp.LinearProperties_s(edge, props)
            rec = {"id": i, "length_mm": props.Mass(), "face_ids": edge_faces[i],
                   "kernel_tolerance_mm": BRep_Tool.Tolerance_s(edge),
                   "degenerated": BRep_Tool.Degenerated_s(edge)}
            if not rec["degenerated"]:
                curve = BRepAdaptor_Curve(edge)
                rec["curve_type"] = curve.GetType().name.replace("GeomAbs_", "")
                if rec["curve_type"] == "Circle":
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
                  "vertices": [{"id": i, "point_mm": xyz(BRep_Tool.Pnt_s(TopoDS.Vertex_s(vertices.FindKey(i))))}
                               for i in range(1, vertices.Extent()+1)],
                  "pmi": pmi,
                  "limitations": ["Kernel tolerances are not manufacturing tolerances.",
                                  "Bounding boxes and face axial spans are not automatically machining dimensions.",
                                  "Assembly instances are imported as combined geometry; no BOM hierarchy is exported."]}
        if analysis_situs_result is not None:
            from step_features import associate
            result["manufacturing"] = associate(result, shape, analysis_situs_result)
            default_review = Path(__file__).resolve().parents[1]/'data/reviews'/(source.name+'.review.json')
            selected_review = Path(review_file) if review_file is not None else default_review
            if review_file is not None or (auto_review and selected_review.is_file()):
                from step_features import apply_reviews
                apply_reviews(result, shape, selected_review)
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
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1]/"work/runs/step-extraction/current/geometry.json")
    args = parser.parse_args()
    if args.output.resolve() == args.input.resolve():
        parser.error("Output must not overwrite the source STEP")
    data = extract(args.input, args.analysis_situs_result, args.review, auto_review=not args.no_auto_review)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staging = args.output.with_suffix(args.output.suffix + ".tmp")
    staging.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    staging.replace(args.output)
    print(args.output)
