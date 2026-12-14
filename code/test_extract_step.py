"""STEP 几何提取、PMI 读取、基础制造特征校验与 B-Rep 重建单元测试。

覆盖模块：
- `extract_step`：STEP 模型解析、单位归一化、语义 PMI（XDE）读取与拓扑索引映射。
- `step_features`：基础孔/槽/腔特征分组、面拓扑匹配、人工复核记录绑定与防陈旧/篡改校验。
- `rebuild_step`：完整 B-Rep JSON 导出与重建 STEP 的几何布尔等价性往返验证。
"""
import math
from pathlib import Path
import tempfile
import unittest

from extract_step import extract, mapped, read_pmi
from step_features import group_features, match_faces
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.TopTools import TopTools_IndexedMapOfShape
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Pnt, gp_Dir
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_GeomTolerance, XCAFDoc_Dimension
from OCP.XCAFDimTolObjects import (XCAFDimTolObjects_GeomToleranceObject,
    XCAFDimTolObjects_GeomToleranceType, XCAFDimTolObjects_DimensionObject,
    XCAFDimTolObjects_DimensionType)


class ExtractionTests(unittest.TestCase):
    """验证 STEP 几何提取、语义 PMI 往返、特征校验、人工复核及 B-Rep 重建的端到端行为。"""

    def setUp(self):
        """为每个用例创建隔离的临时目录与默认 STEP 输出路径。"""
        self.temp = tempfile.TemporaryDirectory(prefix='cdcy-test-')
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/'test.step'

    def write(self, shape):
        """将 OCCT 构造的测试实体写入临时 STEP 文件。"""
        writer = STEPControl_Writer()
        writer.Transfer(shape, STEPControl_AsIs)
        self.assertEqual(writer.Write(str(self.path)), IFSelect_RetDone)

    # --- 基础几何提取、单位归一化与语义 PMI 往返 ---

    def test_box_and_absent_pmi(self):
        self.write(BRepPrimAPI_MakeBox(10, 20, 30).Shape())
        data = extract(self.path)
        self.assertTrue(data['shape_valid'])
        self.assertAlmostEqual(data['overall']['signed_volume_mm3'], 6000)
        for actual, expected in zip(data['overall']['axis_aligned_bbox_mm']['size'], [10, 20, 30]):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(data['overall']['face_count'], 6)
        self.assertEqual(data['overall']['edge_count'], 12)
        self.assertTrue(all(len(f['adjacent_face_ids']) == 4 for f in data['faces']))
        self.assertEqual(data['pmi']['status'], 'not_found_by_xde')
        self.assertIsNone(data['pmi']['design_tolerances'])

    def test_rotated_cylinder_dimensions(self):
        axis = gp_Ax2(gp_Pnt(10, 20, 30), gp_Dir(1, 1, 1))
        self.write(BRepPrimAPI_MakeCylinder(axis, 5, 20).Shape())
        data = extract(self.path)
        cylinders = [f for f in data['faces'] if f['surface_type'] == 'Cylinder']
        self.assertEqual(len(cylinders), 1)
        geo = cylinders[0]['geometry']
        self.assertAlmostEqual(geo['diameter_mm'], 10)
        self.assertAlmostEqual(geo['axial_span_mm'], 20)
        for component in geo['axis_direction']:
            self.assertAlmostEqual(component, 1/math.sqrt(3))
        self.assertAlmostEqual(data['overall']['signed_volume_mm3'], math.pi*25*20, places=6)

    def test_inch_file_normalized_to_mm(self):
        old_unit = Interface_Static.CVal_s('write.step.unit')
        Interface_Static.SetCVal_s('write.step.unit', 'INCH')
        try:
            # OCCT global write.unit also determines this writer's input unit.
            # The emitted coordinates are 1 x 2 x 3, with an INCH unit context.
            self.write(BRepPrimAPI_MakeBox(1, 2, 3).Shape())
        finally:
            Interface_Static.SetCVal_s('write.step.unit', old_unit)
        self.assertIn('CONVERSION_BASED_UNIT', self.path.read_text())
        data = extract(self.path)
        for actual, expected in zip(data['overall']['axis_aligned_bbox_mm']['size'], [25.4, 50.8, 76.2]):
            self.assertAlmostEqual(actual, expected)

    def test_semantic_pmi_roundtrip(self):
        shape = BRepPrimAPI_MakeCylinder(5, 20).Shape()
        doc = TDocStd_Document(TCollection_ExtendedString('BinXCAF'))
        shapes = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
        root = shapes.AddShape(shape, False)
        faces = mapped(shape, TopAbs_FACE)
        side = shapes.AddSubShape(root, faces.FindKey(1))
        cap = shapes.AddSubShape(root, faces.FindKey(2))
        tool = XCAFDoc_DocumentTool.DimTolTool_s(doc.Main())
        tol_label = tool.AddGeomTolerance()
        obj = XCAFDimTolObjects_GeomToleranceObject()
        obj.SetType(XCAFDimTolObjects_GeomToleranceType.XCAFDimTolObjects_GeomToleranceType_Flatness)
        obj.SetValue(0.02)
        XCAFDoc_GeomTolerance.Set_s(tol_label).SetObject(obj)
        tool.SetGeomTolerance(cap, tol_label)
        dim_label = tool.AddDimension()
        dim = XCAFDimTolObjects_DimensionObject()
        dim.SetType(XCAFDimTolObjects_DimensionType.XCAFDimTolObjects_DimensionType_Size_Diameter)
        dim.SetValue(10.0)
        dim.SetUpperTolValue(0.1)
        dim.SetLowerTolValue(0.05)
        XCAFDoc_Dimension.Set_s(dim_label).SetObject(dim)
        tool.SetDimension(side, dim_label)
        old_schema = Interface_Static.CVal_s('write.step.schema')
        Interface_Static.SetCVal_s('write.step.schema', 'AP242DIS')
        try:
            writer = STEPCAFControl_Writer()
            writer.SetDimTolMode(True)
            self.assertTrue(writer.Transfer(doc))
            self.assertEqual(writer.Write(str(self.path)), IFSelect_RetDone)
        finally:
            Interface_Static.SetCVal_s('write.step.schema', old_schema)
        data = extract(self.path)
        self.assertEqual(data['pmi']['status'], 'semantic_pmi_present')
        tolerances = data['pmi']['geometric_tolerances']
        self.assertEqual(len(tolerances), 1)
        self.assertIn('Flatness', tolerances[0]['type'])
        self.assertAlmostEqual(tolerances[0]['value'], 0.02)
        self.assertTrue(tolerances[0]['shape_labels']['first'])
        dimensions = data['pmi']['dimensions']
        self.assertEqual(len(dimensions), 1)
        self.assertAlmostEqual(dimensions[0]['values'][0], 10)
        self.assertAlmostEqual(dimensions[0]['plus_minus']['upper_tolerance'], 0.1)
        self.assertAlmostEqual(dimensions[0]['plus_minus']['lower_tolerance'], 0.05)
        self.assertTrue(dimensions[0]['targets'][0]['face_ids'])
        self.assertEqual(dimensions[0]['targets'][0]['status'], 'mapped_by_shared_topology')
        _, loaded_shape = read_pmi(self.path, with_shape=True)
        side_ids = {f['id'] for f in data['faces'] if f['surface_type'] == 'Cylinder'}
        features = group_features(data, loaded_shape, {'recognize-shafts': side_ids})
        self.assertEqual(len(features), 1)
        self.assertEqual(features[0]['status'], 'validated_simple_geometry')
        self.assertEqual({r['kind'] for r in features[0]['pmi_refs']}, {'dimensions', 'geometric_tolerances'})
        self.assertEqual(dimensions[0]['feature_links'][0]['feature_id'], features[0]['id'])

    # --- 孔与长圆槽/腔特征分组与几何校验 ---

    def group_holes(self):
        """提取当前临时 STEP，并以全部圆柱面作为候选集执行孔特征分组。"""
        data = extract(self.path)
        _, shape = read_pmi(self.path, with_shape=True)
        candidates = {f['id'] for f in data['faces'] if f['surface_type'] == 'Cylinder'}
        return group_features(data, shape, {'recognize-holes': candidates})

    def test_two_separate_through_holes(self):
        block = BRepPrimAPI_MakeBox(40, 30, 20).Shape()
        for x, radius in ((10, 3), (30, 4)):
            cutter = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, 15, -1), gp_Dir(0, 0, 1)), radius, 22).Shape()
            block = BRepAlgoAPI_Cut(block, cutter).Shape()
        self.write(block)
        features = self.group_holes()
        self.assertEqual(len(features), 2)
        self.assertEqual(sorted(f['geometry']['diameter_mm'] for f in features), [6, 8])
        for feature in features:
            self.assertEqual(feature['type'], 'through_hole')
            self.assertEqual(feature['status'], 'validated_simple_geometry')
            self.assertAlmostEqual(feature['geometry']['depth_mm'], 20)

    def test_flat_bottom_blind_hole(self):
        block = BRepPrimAPI_MakeBox(30, 30, 20).Shape()
        cutter = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(15, 15, 8), gp_Dir(0, 0, 1)), 3, 13).Shape()
        self.write(BRepAlgoAPI_Cut(block, cutter).Shape())
        feature, = self.group_holes()
        self.assertEqual(feature['type'], 'flat_bottom_blind_hole')
        self.assertAlmostEqual(feature['geometry']['depth_mm'], 12)
        self.assertEqual(len(feature['support_face_ids']), 1)

    def test_rotated_through_hole(self):
        block = BRepPrimAPI_MakeBox(30, 30, 30).Shape()
        cutter = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-1, 15, 15), gp_Dir(1, 0, 0)), 3, 32).Shape()
        self.write(BRepAlgoAPI_Cut(block, cutter).Shape())
        feature, = self.group_holes()
        self.assertEqual(feature['type'], 'through_hole')
        self.assertAlmostEqual(feature['geometry']['depth_mm'], 30)
        self.assertEqual(feature['geometry']['axis_direction'], [1, 0, 0])

    def test_outer_cylinder_is_not_a_hole(self):
        self.write(BRepPrimAPI_MakeCylinder(5, 20).Shape())
        feature, = self.group_holes()
        self.assertEqual(feature['status'], 'needs_review')
        self.assertIsNone(feature['geometry']['depth_mm'])

    def test_intersecting_holes_not_assigned_simple_depth(self):
        block = BRepPrimAPI_MakeBox(30, 30, 20).Shape()
        for x in (13, 17):
            cutter = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, 15, -1), gp_Dir(0, 0, 1)), 3, 22).Shape()
            block = BRepAlgoAPI_Cut(block, cutter).Shape()
        self.write(block)
        for feature in self.group_holes():
            self.assertEqual(feature['status'], 'needs_review')
            self.assertIsNone(feature['geometry']['depth_mm'])

    def slot_case(self, bottom, expected_type, expected_depth):
        """构造带两端圆弧的通/盲长圆槽实体，校验归类与宽、长、深尺寸。"""
        block = BRepPrimAPI_MakeBox(40, 30, 20).Shape()
        cutter = BRepPrimAPI_MakeBox(gp_Pnt(12, 12, bottom), 10, 6, 22-bottom).Shape()
        for x in (12, 22):
            cap = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, 15, bottom), gp_Dir(0,0,1)), 3, 22-bottom).Shape()
            cutter = BRepAlgoAPI_Fuse(cutter, cap).Shape()
        self.write(BRepAlgoAPI_Cut(block, cutter).Shape())
        data = extract(self.path)
        _, shape = read_pmi(self.path, with_shape=True)
        walls = set()
        for f in data['faces']:
            if f['surface_type'] == 'Cylinder':
                walls.add(f['id'])
            elif f['surface_type'] == 'Plane' and any(abs(f['centroid_mm'][1]-y) < 1e-5 for y in (12,18)):
                walls.add(f['id'])
        feature, = group_features(data, shape, {'recognize-cavities': walls})
        self.assertEqual(feature['type'], expected_type)
        self.assertEqual(feature['status'], 'validated_simple_geometry')
        self.assertAlmostEqual(feature['geometry']['width_mm'], 6)
        self.assertAlmostEqual(feature['geometry']['overall_length_mm'], 16)
        self.assertAlmostEqual(feature['geometry']['depth_mm'], expected_depth)

    def test_through_obround_slot(self):
        self.slot_case(-1, 'through_obround_slot', 20)

    def test_flat_bottom_obround_pocket(self):
        self.slot_case(8, 'flat_bottom_obround_pocket', 12)

    # --- 面拓扑映射与候选文件源一致性校验 ---

    def test_face_mapping_does_not_assume_same_indices(self):
        shape = BRepPrimAPI_MakeBox(10, 20, 30).Shape()
        original = mapped(shape, TopAbs_FACE)
        reversed_map = TopTools_IndexedMapOfShape()
        for i in range(original.Extent(), 0, -1):
            reversed_map.Add(original.FindKey(i))
        mapping, unresolved = match_faces(original, reversed_map)
        self.assertFalse(unresolved)
        self.assertEqual(mapping, {i: 7-i for i in range(1, 7)})

    def test_coincident_faces_are_left_ambiguous(self):
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
        shape = BRepPrimAPI_MakeBox(10, 20, 30).Shape()
        original = mapped(shape, TopAbs_FACE)
        copied = mapped(BRepBuilderAPI_Copy(shape).Shape(), TopAbs_FACE)
        duplicates = TopTools_IndexedMapOfShape()
        for face_map in (original, copied):
            for i in range(1, face_map.Extent()+1):
                duplicates.Add(face_map.FindKey(i))
        mapping, unresolved = match_faces(original, duplicates)
        self.assertFalse(mapping)
        self.assertEqual(len(unresolved), 6)

    def test_mismatched_candidates_rejected(self):
        import json
        self.write(BRepPrimAPI_MakeBox(10, 20, 30).Shape())
        path = Path(self.temp.name)/'result.json'
        path.write_text(json.dumps({'source_sha256': '0'*64}))
        with self.assertRaisesRegex(ValueError, 'different source STEP'):
            extract(self.path, path)

    # --- 人工复核记录绑定、陈旧/篡改拦截与复合特征归并 ---

    def test_bound_human_review_and_stale_review_rejection(self):
        import copy
        import json
        from step_features import apply_reviews, face_fingerprint
        from OCP.TopoDS import TopoDS
        block = BRepPrimAPI_MakeBox(30, 30, 20).Shape()
        cutter = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(15,15,-1), gp_Dir(0,0,1)), 3, 22).Shape()
        self.write(BRepAlgoAPI_Cut(block, cutter).Shape())
        original = extract(self.path)
        _, shape = read_pmi(self.path, with_shape=True)
        fid = next(f['id'] for f in original['faces'] if f['surface_type'] == 'Cylinder')
        original['manufacturing'] = {
            'face_mapping': {'analysis_situs_to_geometry': {34: fid}},
            'features': [{'id': 'F1', 'face_ids': [fid], 'type': 'blend_candidate_group',
                          'status': 'needs_review', 'issues': ['automatic_classification_unresolved'], 'geometry': {},
                          'design_tolerances': None}],
            'summary': {'needs_review': 1, 'validated_simple_features': 0}}
        confirmation = {'analysis_situs_face_id': 34, 'face_fingerprint': face_fingerprint(TopoDS.Face_s(mapped(shape,TopAbs_FACE).FindKey(fid))),
                        'decision': 'confirmed', 'type': 'internal_fillet', 'radius_mm': 3, 'confirmed_by': 'user'}
        review = {'schema': 'cdcy.feature-review.v1', 'source_sha256': original['source']['sha256'],
                  'confirmations': [confirmation]}
        path = Path(self.temp.name)/'review.json'
        path.write_text(json.dumps(review))
        data = copy.deepcopy(original)
        apply_reviews(data, shape, path)
        feature = data['manufacturing']['features'][0]
        self.assertEqual(feature['status'], 'human_confirmed')
        self.assertEqual(feature['geometry']['radius_mm'], 3)
        self.assertEqual(data['manufacturing']['summary']['needs_review'], 0)
        self.assertEqual(data['manufacturing']['summary']['validated_simple_features'], 0)
        self.assertIsNone(feature['design_tolerances'])
        for field, wrong, message in [('source_sha256', '0'*64, 'stale'),
                                      ('face_fingerprint', '0'*64, 'geometry changed'),
                                      ('radius_mm', 4, 'radius disagrees')]:
            changed = copy.deepcopy(review)
            if field == 'source_sha256':
                changed[field] = wrong
            else:
                changed['confirmations'][0][field] = wrong
            path.write_text(json.dumps(changed))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                apply_reviews(copy.deepcopy(original), shape, path)

    def confirm_compound(self, kind):
        """校验复合特征（沉头孔/钻尖盲孔）人工复核记录的完整性拦截与多记录归并逻辑。"""
        import json
        from OCP.TopoDS import TopoDS
        from step_features import apply_reviews, face_fingerprint
        data = extract(self.path)
        _,shape = read_pmi(self.path,with_shape=True)
        cylinders = {f['id'] for f in data['faces'] if f['surface_type']=='Cylinder'}
        if kind == 'counterbore':
            bottom = {f['id'] for f in data['faces'] if f['surface_type']=='Plane' and
                      len(set(f['adjacent_face_ids']) & cylinders) >= 2}
        else:
            bottom = {f['id'] for f in data['faces'] if f['surface_type']=='Cone'}
        features = group_features(data,shape,{'recognize-holes':cylinders,'recognize-cavities':bottom})
        data['manufacturing'] = {'features':features, 'summary':{},
                                'face_mapping':{'analysis_situs_to_geometry':{i:i for i in cylinders|bottom}}}
        face_map=mapped(shape,TopAbs_FACE)
        record={'decision':'confirmed','confirmed_by':'user','type':kind,
                'analysis_situs_face_ids':sorted(cylinders|bottom),
                'face_fingerprints':{str(i):face_fingerprint(TopoDS.Face_s(face_map.FindKey(i))) for i in cylinders|bottom}}
        review={'schema':'cdcy.feature-review.v1','source_sha256':data['source']['sha256'],'confirmations':[record]}
        path=Path(self.temp.name)/'review.json'; path.write_text(json.dumps(review))
        incomplete=json.loads(json.dumps(review))
        incomplete['confirmations'][0]['analysis_situs_face_ids'].pop()
        path.write_text(json.dumps(incomplete))
        with self.assertRaises(ValueError):
            apply_reviews(data,shape,path)
        path.write_text(json.dumps(review))
        apply_reviews(data,shape,path)
        self.assertEqual(len(data['manufacturing']['features']),1)
        feature=data['manufacturing']['features'][0]
        self.assertEqual(feature['status'],'human_confirmed')
        self.assertEqual(data['manufacturing']['summary']['needs_review'],0)
        self.assertEqual(data['manufacturing']['summary']['validated_simple_features'],0)
        self.assertEqual(set(feature['face_ids']),cylinders|bottom)
        self.assertIsNone(feature['design_tolerances'])
        return feature

    def test_counterbore_confirmation_merges_wall_and_shoulder_records(self):
        block=BRepPrimAPI_MakeBox(30,30,20).Shape()
        for radius,z,height in ((3,-1,22),(5,12,10)):
            cutter=BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(15,15,z),gp_Dir(0,0,1)),radius,height).Shape()
            block=BRepAlgoAPI_Cut(block,cutter).Shape()
        self.write(block)
        feature=self.confirm_compound('counterbore')
        self.assertAlmostEqual(feature['geometry']['counterbore_diameter_mm'],10)
        self.assertAlmostEqual(feature['geometry']['pilot_diameter_mm'],6)
        self.assertAlmostEqual(feature['geometry']['counterbore_depth_mm'],8)
        self.assertAlmostEqual(feature['geometry']['total_depth_mm'],20)
        self.assertEqual(len(feature['supersedes_feature_ids']),3)

    def test_drill_bottom_confirmation_keeps_cylinder_and_tip_depth_separate(self):
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone
        radius=2.5; height=radius/math.tan(math.radians(59))
        cylinder=BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(15,15,15),gp_Dir(0,0,1)),radius,16).Shape()
        cone=BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(15,15,15-height),gp_Dir(0,0,1)),0,radius,height).Shape()
        cutter=BRepAlgoAPI_Fuse(cylinder,cone).Shape()
        self.write(BRepAlgoAPI_Cut(BRepPrimAPI_MakeBox(30,30,30).Shape(),cutter).Shape())
        feature=self.confirm_compound('drill_point_blind_hole')
        self.assertAlmostEqual(feature['geometry']['diameter_mm'],5)
        self.assertAlmostEqual(feature['geometry']['cylindrical_depth_mm'],15)
        self.assertAlmostEqual(feature['geometry']['drill_point_angle_deg'],118)
        self.assertAlmostEqual(feature['geometry']['total_depth_to_tip_mm'],15+height)

    def test_mixed_round_and_chamfer_review_splits_without_losing_remaining_faces(self):
        import copy,json
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone
        from OCP.TopoDS import TopoDS
        from step_features import apply_reviews,face_fingerprint
        cylinder=BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(15,15,-1),gp_Dir(0,0,1)),5,22).Shape()
        cone=BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(15,15,19.5),gp_Dir(0,0,1)),5,5.5,0.5).Shape()
        self.write(BRepAlgoAPI_Cut(BRepPrimAPI_MakeBox(30,30,20).Shape(),BRepAlgoAPI_Fuse(cylinder,cone).Shape()).Shape())
        data=extract(self.path); _,shape=read_pmi(self.path,with_shape=True)
        ids={f['id'] for f in data['faces'] if f['surface_type'] in ('Cylinder','Cone')}
        data['manufacturing']={'features':group_features(data,shape,{'recognize-blends':ids}),
                               'summary':{},'face_mapping':{'analysis_situs_to_geometry':{i:i for i in ids}}}
        records=[]; face_map=mapped(shape,TopAbs_FACE)
        for f in data['faces']:
            if f['id'] not in ids: continue
            rec={'decision':'confirmed','confirmed_by':'user','analysis_situs_face_id':f['id'],
                 'face_fingerprint':face_fingerprint(TopoDS.Face_s(face_map.FindKey(f['id'])))}
            if f['surface_type']=='Cylinder': rec.update(type='internal_fillet',radius_mm=5)
            else: rec.update(type='conical_chamfer',reported_cone_included_angle_deg=90)
            records.append(rec)
        path=Path(self.temp.name)/'review.json'
        base={'schema':'cdcy.feature-review.v1','source_sha256':data['source']['sha256']}
        path.write_text(json.dumps({**base,'confirmations':[r for r in records if r['type']=='internal_fillet']}))
        partial=copy.deepcopy(data); apply_reviews(partial,shape,path)
        self.assertEqual(partial['manufacturing']['summary']['needs_review'],1)
        self.assertEqual({i for f in partial['manufacturing']['features'] for i in f['face_ids']},ids)
        wrong=copy.deepcopy(records)
        for r in wrong:
            if r['type']=='conical_chamfer': r['reported_cone_included_angle_deg']=45
        path.write_text(json.dumps({**base,'confirmations':wrong}))
        with self.assertRaisesRegex(ValueError,'included angle'):
            apply_reviews(copy.deepcopy(data),shape,path)
        path.write_text(json.dumps({**base,'confirmations':records}))
        apply_reviews(data,shape,path)
        features=data['manufacturing']['features']
        self.assertEqual(len(features),2)
        self.assertEqual(len({f['id'] for f in features}),2)
        self.assertEqual(data['manufacturing']['summary']['needs_review'],0)
        chamfer=next(f for f in features if f['type']=='conical_chamfer')
        self.assertAlmostEqual(chamfer['geometry']['chamfer_angle_deg'],45)
        self.assertAlmostEqual(chamfer['geometry']['cone_included_angle_deg'],90)
        self.assertAlmostEqual(chamfer['geometry']['c_size_mm'],0.5)

    def test_external_round_review_preserves_outer_orientation(self):
        import json
        from OCP.TopoDS import TopoDS
        from step_features import apply_reviews,face_fingerprint
        self.write(BRepPrimAPI_MakeCylinder(5,20).Shape())
        data=extract(self.path); _,shape=read_pmi(self.path,with_shape=True)
        fid=next(f['id'] for f in data['faces'] if f['surface_type']=='Cylinder')
        data['manufacturing']={'features':group_features(data,shape,{'recognize-blends':{fid}}),
                               'summary':{},'face_mapping':{'analysis_situs_to_geometry':{fid:fid}}}
        record={'decision':'confirmed','confirmed_by':'user','type':'external_fillet','radius_mm':5,
                'analysis_situs_face_id':fid,'face_fingerprint':face_fingerprint(TopoDS.Face_s(mapped(shape,TopAbs_FACE).FindKey(fid)))}
        path=Path(self.temp.name)/'review.json'; path.write_text(json.dumps({'schema':'cdcy.feature-review.v1',
                   'source_sha256':data['source']['sha256'],'confirmations':[record]}))
        apply_reviews(data,shape,path)
        self.assertEqual(data['manufacturing']['features'][0]['type'],'external_fillet')

    def test_external_flange_confirmation_preserves_span_and_unknown_thickness(self):
        import copy
        import json
        from OCP.TopoDS import TopoDS
        from step_features import apply_reviews, face_fingerprint
        for slotted in (False,True):
            with self.subTest(slotted=slotted):
                solid=BRepPrimAPI_MakeCylinder(11.5,7.5).Shape()
                if slotted:
                    slot=BRepPrimAPI_MakeBox(gp_Pnt(-12,-3,5.5),24,6,3).Shape()
                    solid=BRepAlgoAPI_Cut(solid,slot).Shape()
                self.write(solid)
                data=extract(self.path); _,shape=read_pmi(self.path,with_shape=True)
                ids=[f['id'] for f in data['faces'] if f['surface_type']=='Cylinder']
                data['manufacturing']={'features':[{'id':'F0001','type':'shaft_candidate',
                    'status':'needs_review','face_ids':ids,'support_face_ids':[],
                    'issues':['end_condition_unresolved'],'pmi_refs':[],'design_tolerances':None}],
                    'summary':{},'face_mapping':{'analysis_situs_to_geometry':{i:i for i in ids}}}
                face_map=mapped(shape,TopAbs_FACE)
                record={'decision':'confirmed','confirmed_by':'user','type':'external_cylindrical_flange',
                    'diameter_mm':23,'flange_position':'upper' if slotted else 'lower',
                    'slot_present':True if slotted else None,'analysis_situs_face_ids':ids,
                    'face_fingerprints':{str(i):face_fingerprint(TopoDS.Face_s(face_map.FindKey(i))) for i in ids}}
                review={'schema':'cdcy.feature-review.v1','source_sha256':data['source']['sha256'],'confirmations':[record]}
                path=Path(self.temp.name)/'review.json'
                bad=copy.deepcopy(review); bad['confirmations'][0]['diameter_mm']=11.5
                path.write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError,'diameter disagrees'):
                    apply_reviews(copy.deepcopy(data),shape,path)
                bad=copy.deepcopy(review); bad['confirmations'][0]['analysis_situs_face_ids']=[]
                path.write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError,'missing or duplicate'):
                    apply_reviews(copy.deepcopy(data),shape,path)
                path.write_text(json.dumps(review)); apply_reviews(data,shape,path)
                feature=data['manufacturing']['features'][0]; g=feature['geometry']
                self.assertEqual(feature['type'],'external_cylindrical_flange')
                self.assertEqual(feature['status'],'human_confirmed')
                self.assertAlmostEqual(g['diameter_mm'],23)
                self.assertAlmostEqual(g['axial_span_mm'],7.5)
                self.assertIsNone(g['flange_total_thickness_mm'])
                self.assertIsNone(g['depth_mm'])
                self.assertIsNone(feature['design_tolerances'])
                self.assertEqual(g['wall_condition'],'partial_or_intersected' if slotted else 'complete_cylindrical_band')
                self.assertEqual(data['manufacturing']['summary']['needs_review'],0)

    def test_external_flange_rejects_inner_hole_wall(self):
        from step_features import reviewed_external_flange
        solid=BRepAlgoAPI_Cut(BRepPrimAPI_MakeBox(30,30,10).Shape(),
            BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(15,15,-1),gp_Dir(0,0,1)),5,12).Shape()).Shape()
        self.write(solid)
        data=extract(self.path); _,shape=read_pmi(self.path,with_shape=True)
        ids=[f['id'] for f in data['faces'] if f['surface_type']=='Cylinder']
        with self.assertRaisesRegex(ValueError,'outer cylinder'):
            reviewed_external_flange(data,shape,ids,{'diameter_mm':10,'flange_position':'lower'})

    def test_open_counterbore_review_merges_pilot_and_partial_wall(self):
        import copy
        import json
        from OCP.TopoDS import TopoDS
        from step_features import apply_reviews, face_fingerprint
        block=BRepPrimAPI_MakeBox(30,30,20).Shape()
        for radius,z,height in ((3,-1,22),(5,12,10)):
            cutter=BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(4,15,z),gp_Dir(0,0,1)),radius,height).Shape()
            block=BRepAlgoAPI_Cut(block,cutter).Shape()
        self.write(block)
        data=extract(self.path); _,shape=read_pmi(self.path,with_shape=True)
        cylinders={f['id'] for f in data['faces'] if f['surface_type']=='Cylinder'}
        large={f['id'] for f in data['faces'] if f['surface_type']=='Cylinder' and f['geometry']['radius_mm']>4}
        floor=next(f['id'] for f in data['faces'] if f['surface_type']=='Plane' and cylinders.issubset(f['adjacent_face_ids']))
        features=group_features(data,shape,{'recognize-holes':cylinders-large,'recognize-blends':large})
        data['manufacturing']={'features':features,'summary':{},'face_mapping':{
            'analysis_situs_to_geometry':{i:i for i in cylinders|{floor}}}}
        face_map=mapped(shape,TopAbs_FACE)
        fingerprint=lambda i:face_fingerprint(TopoDS.Face_s(face_map.FindKey(i)))
        record={'decision':'confirmed','confirmed_by':'user','type':'open_counterbore',
                'analysis_situs_face_ids':sorted(cylinders),
                'face_fingerprints':{str(i):fingerprint(i) for i in cylinders},
                'analysis_situs_context_face_ids':[floor],'context_face_fingerprints':{str(floor):fingerprint(floor)}}
        review={'schema':'cdcy.feature-review.v1','source_sha256':data['source']['sha256'],'confirmations':[record]}
        path=Path(self.temp.name)/'review.json'
        bad=copy.deepcopy(review); bad['confirmations'][0]['context_face_fingerprints'][str(floor)]='0'*64
        path.write_text(json.dumps(bad))
        with self.assertRaisesRegex(ValueError,'context changed'):
            apply_reviews(copy.deepcopy(data),shape,path)
        bad=copy.deepcopy(review); bad['confirmations'][0]['analysis_situs_face_ids']=sorted(large)
        path.write_text(json.dumps(bad))
        with self.assertRaises(ValueError):
            apply_reviews(copy.deepcopy(data),shape,path)
        path.write_text(json.dumps(review)); apply_reviews(data,shape,path)
        self.assertEqual(len(data['manufacturing']['features']),1)
        feature=data['manufacturing']['features'][0]; g=feature['geometry']
        self.assertEqual(feature['type'],'open_counterbore')
        self.assertEqual(feature['status'],'human_confirmed')
        self.assertEqual(set(feature['face_ids']),cylinders)
        self.assertNotIn(floor,feature['support_face_ids'])
        self.assertEqual(g['wall_condition'],'side_open')
        self.assertAlmostEqual(g['counterbore_depth_mm'],8)
        self.assertAlmostEqual(g['pilot_segment_length_mm'],12)
        self.assertAlmostEqual(g['counterbore_diameter_mm'],10)
        self.assertAlmostEqual(g['pilot_diameter_mm'],6)
        self.assertLess(g['remaining_wall_sweep_deg'],360)
        self.assertIsNone(feature['design_tolerances'])
        self.assertEqual(data['manufacturing']['summary']['needs_review'],0)

    def test_open_counterbore_rejects_complete_large_wall(self):
        from step_features import reviewed_open_counterbore
        block=BRepPrimAPI_MakeBox(30,30,20).Shape()
        for radius,z,height in ((3,-1,22),(5,12,10)):
            block=BRepAlgoAPI_Cut(block,BRepPrimAPI_MakeCylinder(
                gp_Ax2(gp_Pnt(15,15,z),gp_Dir(0,0,1)),radius,height).Shape()).Shape()
        self.write(block)
        data=extract(self.path); _,shape=read_pmi(self.path,with_shape=True)
        ids={f['id'] for f in data['faces'] if f['surface_type']=='Cylinder'}
        floor=next(f['id'] for f in data['faces'] if f['surface_type']=='Plane' and ids.issubset(f['adjacent_face_ids']))
        with self.assertRaisesRegex(ValueError,'must be partial'):
            reviewed_open_counterbore(data,shape,sorted(ids),[floor])

    def interrupted_hole_fixture(self, blind=False):
        """构造被铣削台阶截断的横孔实体（支持通孔/盲孔），返回提取数据、实体、孔壁面与台阶平面。"""
        box=BRepPrimAPI_MakeBox(30,10,10).Shape()
        cylinder=BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(15,-1,5.4),gp_Dir(0,1,0)),1.65,8 if blind else 12).Shape()
        cut_y=5.5 if blind else 8.5
        step=BRepPrimAPI_MakeBox(gp_Pnt(0,cut_y,6),30,11-cut_y,5).Shape()
        shape=BRepAlgoAPI_Cut(BRepAlgoAPI_Cut(box,cylinder).Shape(),step).Shape()
        self.write(shape)
        data=extract(self.path); _,loaded=read_pmi(self.path,with_shape=True)
        ids=[f['id'] for f in data['faces'] if f['surface_type']=='Cylinder']
        plane=next(f['id'] for f in data['faces'] if f['surface_type']=='Plane' and
                   abs(f['geometry']['point_mm'][1]-cut_y)<1e-5 and abs(f['geometry']['surface_normal'][1])>0.99)
        return data,loaded,ids,plane

    def test_milled_step_interrupted_through_hole(self):
        from step_features import reviewed_interrupted_hole
        data,shape,ids,plane=self.interrupted_hole_fixture()
        g=reviewed_interrupted_hole(data,shape,ids,[plane])
        self.assertAlmostEqual(g['diameter_mm'],3.3)
        self.assertAlmostEqual(g['nominal_axial_extent_mm'],10)
        self.assertIsNone(g['depth_mm'])
        self.assertLess(g['remaining_wall_area_mm2'],g['full_cylinder_envelope_area_mm2'])
        mouth=next(f['id'] for f in data['faces'] if f['surface_type']=='Plane' and
                   abs(f['geometry']['point_mm'][1])<1e-5 and abs(f['geometry']['surface_normal'][1])>0.99)
        with self.assertRaisesRegex(ValueError,'interior axial span'):
            reviewed_interrupted_hole(data,shape,ids,[mouth])

    def test_milled_step_does_not_make_a_blind_hole_through(self):
        from step_features import reviewed_interrupted_hole
        data,shape,ids,plane=self.interrupted_hole_fixture(blind=True)
        with self.assertRaisesRegex(ValueError,'exit the solid'):
            reviewed_interrupted_hole(data,shape,ids,[plane])

    # --- 完整 B-Rep JSON 导出与重建实体布尔等价性往返 ---

    def test_full_brep_json_roundtrip_with_cone_and_hole(self):
        import json
        import rebuild_step
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
        from OCP.TopAbs import TopAbs_SOLID
        block = BRepPrimAPI_MakeBox(40, 30, 20).Shape()
        cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(20, 15, 8), gp_Dir(0, 0, 1)), 4.0, 14.0).Shape()
        tip = BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(20, 15, 8), gp_Dir(0, 0, -1)), 4.0, 0.0, 2.5).Shape()
        drill = BRepAlgoAPI_Fuse(cyl, tip).Shape()
        part = BRepAlgoAPI_Cut(block, drill).Shape()
        self.write(part)
        data = extract(self.path, auto_review=False)
        self.assertTrue(rebuild_step.has_full_brep(data))
        self.assertIn('topology', data)
        self.assertTrue(all('wires' in f for f in data['faces']))
        self.assertTrue(all('vertex_ids' in e for e in data['edges']))
        jpath = Path(self.temp.name) / 'part.json'
        spath = Path(self.temp.name) / 'rebuilt.step'
        jpath.write_text(json.dumps(data), encoding='utf-8')
        rebuild_step.rebuild(jpath, spath)
        _, rebuilt = read_pmi(spath, with_shape=True)
        _, orig = read_pmi(self.path, with_shape=True)
        for a, b in ((orig, rebuilt), (rebuilt, orig)):
            cut = BRepAlgoAPI_Cut(a, b)
            self.assertTrue(cut.IsDone())
            self.assertEqual(mapped(cut.Shape(), TopAbs_SOLID).Extent(), 0)


if __name__ == '__main__':
    unittest.main()
