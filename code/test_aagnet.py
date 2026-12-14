"""AAGNet 评测映射、解码器、几何约束修正与边倒圆/倒角发现回归测试。

覆盖模块：
- `aagnet.common` / `aagnet.evaluate` / `aagnet.infer`：几何签名唯一映射、复核网页分组与面板、
  评测统计口径及基线 logits 解码。
- `aagnet.constrained_evaluate`：倒圆倒角与复合孔评测打分、复核降噪统计。
- `aagnet.refine` / `aagnet.compound` / `production_features`：简单孔拆分、内外表面判定、
  复合孔（沉头孔/开口沉头孔/钻尖盲孔/多级台阶孔）几何发现、实体空腔校核及圆角/倒角识别。
"""
import unittest
import copy
from pathlib import Path
import tempfile
import numpy as np
from aagnet.common import unique_mapping
from aagnet.evaluate import metrics,CLASS_MAP,viewer_groups,review_panel
from aagnet.infer import proposals_from_logits
from aagnet.refine import constrain,cylindrical_side,same_cylinder
from aagnet.constrained_evaluate import compound_comparison,compound_metrics,finishing_comparison,review_reduction
from extract_step import extract,read_pmi,mapped
from step_features import signature
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut,BRepAlgoAPI_Fuse
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox,BRepPrimAPI_MakeCylinder,BRepPrimAPI_MakeCone
from OCP.gp import gp_Ax2,gp_Pnt,gp_Dir
from OCP.STEPControl import STEPControl_Writer,STEPControl_AsIs
from OCP.TopAbs import TopAbs_FACE
from OCP.TopoDS import TopoDS
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet,BRepFilletAPI_MakeChamfer
from OCP.BRepAdaptor import BRepAdaptor_Curve,BRepAdaptor_Surface
from OCP.BRepFeat import BRepFeat_SplitShape
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCP.TopAbs import TopAbs_EDGE


class AAGNetEvaluationTests(unittest.TestCase):
    """验证复核视图分组、几何签名映射、评测指标口径、神经解码与复合/修饰特征打分规则。"""

    # --- 复核面板分组与几何签名映射 ---

    def test_review_groups_preserve_table_indices_and_stages(self):
        model={'comparison':[{'reference_id':'F01','reference_type':'through_hole','geometry_face_ids':[4]}]}
        original={'features':[{'id':'P01','class':'through_hole','geometry_face_ids':[4,5]}]}
        current={'features':[{'id':'C01','class':'through_hole','geometry_face_ids':[4],
                              'status':'needs_review','issues':['end_ring_not_complete']}]}
        groups=viewer_groups(model,current,original,current)
        self.assertEqual([g['stage'] for g in groups],['reference','current','raw','previous'])
        self.assertEqual(groups[1]['issues'],['端部圆周不完整'])
        self.assertEqual(groups[2]['faces'],[4,5])
        self.assertEqual(groups[2]['status'],'raw_neural_prediction')
        self.assertEqual(review_panel(1,True,True).count('<canvas'),2)
        single=review_panel(0,False,False)
        self.assertEqual(single.count('<canvas'),1)
        self.assertNotIn('几何约束修正',single)

    def test_mapping_uses_geometry_not_index(self):
        predicted={0:{'kind':'Cylinder:TopAbs_REVERSED','values':[20.,1.,2.]},
                   1:{'kind':'Plane:TopAbs_FORWARD','values':[30.,3.,4.]}}
        reference={17:('Plane:TopAbs_FORWARD',[30.,3.,4.]),
                   42:('Cylinder:TopAbs_REVERSED',[20.00000001,1.,2.])}
        self.assertEqual(unique_mapping(predicted,reference),{0:42,1:17})

    def test_ambiguous_or_missing_geometry_mapping_is_rejected(self):
        predicted={0:{'kind':'Plane:TopAbs_FORWARD','values':[1.]}}
        with self.assertRaisesRegex(ValueError,'Ambiguous/incomplete'):
            unique_mapping(predicted,{7:('Plane:TopAbs_FORWARD',[1.]),8:('Plane:TopAbs_FORWARD',[1.])})
        with self.assertRaises(ValueError):
            unique_mapping(predicted,{7:('Plane:TopAbs_REVERSED',[1.])})

    # --- 评测口径、解码器与修饰/复合特征打分 ---

    def test_unsupported_classes_are_not_counted_as_wrong(self):
        rows=[{'expected_broad_class':'round','face_total':2,'face_correct':1,
               'exact_group_match':True,'exact_group_and_class_match':False},
              {'expected_broad_class':None,'face_total':None,'face_correct':None}]
        result=metrics(rows)
        self.assertEqual(result['known_features'],2)
        self.assertEqual(result['class_mappable_features'],1)
        self.assertEqual(result['no_direct_class_features'],1)
        self.assertEqual(result['face_agreement'],0.5)
        self.assertEqual(result['exact_group_matches'],1)
        self.assertEqual(result['exact_group_and_class_matches'],0)
        self.assertNotIn('through_obround_slot',CLASS_MAP)
        self.assertNotIn('external_cylindrical_flange',CLASS_MAP)
        self.assertNotIn('open_counterbore',CLASS_MAP)

    def test_decoder_preserves_upstream_group_merges_and_discards_stock(self):
        semantic=np.zeros((4,25)); semantic[:3,1]=10; semantic[3,24]=10
        affinity=np.eye(4); affinity[:3,:3]=1
        groups=proposals_from_logits(semantic,affinity,np.zeros(4))
        self.assertEqual(len(groups),1)
        self.assertEqual(groups[0]['class'],'through_hole')
        self.assertEqual(groups[0]['aagnet_face_indices'],[0,1,2])

    def test_finishing_reference_match_requires_subtype_dimensions_and_checked_status(self):
        ref={'id':'F1','type':'internal_fillet','status':'human_confirmed','face_ids':[1],
             'geometry':{'radius_mm':2,'axial_span_mm':10}}
        production={'manufacturing':{'features':[ref]}}
        feature={'id':'C1','class':'internal_fillet','geometry_face_ids':[1],
                 'geometry':dict(ref['geometry']),'status':'geometry_checks_passed'}
        def score(f):return finishing_comparison(production,{'features':[f]})[0]
        self.assertTrue(score(feature)['all_checks_match'])
        for key,value in [('class','external_fillet'),('status','needs_review')]:
            wrong=copy.deepcopy(feature);wrong[key]=value
            self.assertFalse(score(wrong)['all_checks_match'])
        wrong=copy.deepcopy(feature);wrong['geometry']['radius_mm']=3
        self.assertFalse(score(wrong)['all_checks_match'])

    def test_review_reduction_distinguishes_partial_resolution_and_missing_faces(self):
        previous={'features':[{'status':'needs_review','geometry_face_ids':[1,2]}]}
        current={'features':[{'status':'geometry_checks_passed','geometry_face_ids':[1],'structure_type':'internal_fillet'},
                             {'status':'needs_review','geometry_face_ids':[2]}]}
        r=review_reduction(previous,current)
        self.assertEqual(r['previous_groups_fully_geometry_checked'],0)
        self.assertEqual(r['previous_groups_partly_geometry_checked'],1)
        self.assertEqual(r['before_unique_faces'],2);self.assertEqual(r['after_unique_faces'],1)
        current['features'].pop()
        self.assertEqual(review_reduction(previous,current)['previous_review_faces_absent_without_passing'],[2])
        prior={'features':[{'status':'geometry_checks_passed','geometry_face_ids':[3],'structure_type':'internal_fillet'}]}
        self.assertEqual(review_reduction(prior,prior)['newly_recognized_finishing_faces_outside_previous_review'],0)

    def test_compound_scoring_requires_dimensions_roles_context_and_checked_status(self):
        geometry={'pilot_diameter_mm':6,'counterbore_diameter_mm':10,'counterbore_depth_mm':8,
                  'pilot_segment_length_mm':12,'total_depth_mm':20,'shoulder_context_face_ids':[9]}
        roles={'pilot_wall':[1],'counterbore_wall':[2]}
        production={'manufacturing':{'features':[{'id':'F0001','type':'open_counterbore',
            'status':'human_confirmed','face_ids':[1,2],'geometry':geometry,'component_roles':roles}]}}
        feature={'id':'C0001','class':'open_counterbore','geometry_face_ids':[2,1],
            'status':'geometry_checks_passed','geometry':dict(geometry),'component_roles':roles,'context_face_ids':[9]}
        def score(f): return compound_comparison(production,{'features':[f]})[0]
        self.assertTrue(score(feature)['all_checks_match'])
        for key,value in [('status','needs_review'),('context_face_ids',[]),('component_roles',{'pilot_wall':[2],'counterbore_wall':[1]})]:
            wrong=copy.deepcopy(feature); wrong[key]=value
            self.assertFalse(score(wrong)['all_checks_match'])
        wrong=copy.deepcopy(feature); wrong['geometry']['counterbore_depth_mm']=9
        row=score(wrong)
        self.assertTrue(row['exact_structure_and_group_match'])
        self.assertFalse(row['dimensions_match'])
        result=compound_metrics([row])
        self.assertEqual(result['open_counterbore']['exact_structure_and_group_matches'],1)
        self.assertEqual(result['open_counterbore']['all_checks_matches'],0)
        self.assertEqual(compound_comparison(production,{'features':[]})[0]['candidate_id'],None)


class GeometryConstraintTests(unittest.TestCase):
    """验证几何约束引擎（`constrain`）在孔拆分、内外壁判定与复合孔发现中的准确性与防泄题隔离。"""

    def fixture(self,solid):
        """将 OCCT 实体导出为临时 STEP，并构造面索引故意错位的模拟 AAGNet 原始预测数据。"""
        temp=tempfile.TemporaryDirectory(prefix='cdcy-constraint-test-'); self.addCleanup(temp.cleanup)
        path=Path(temp.name)/'part.step'
        writer=STEPControl_Writer(); writer.Transfer(solid,STEPControl_AsIs); writer.Write(str(path))
        geometry=extract(path,auto_review=False); _,shape=read_pmi(path,with_shape=True)
        faces=mapped(shape,TopAbs_FACE)
        predicted=[]; cylinder_indices=[]
        for i in range(1,faces.Extent()+1):
            kind,values=signature(TopoDS.Face_s(faces.FindKey(i)))
            label='through_hole' if geometry['faces'][i-1]['surface_type']=='Cylinder' else 'stock'
            # Deliberately use indices unrelated to reference face ids.
            index=100+i
            predicted.append({'aagnet_face_index':index,'signature':{'kind':kind,'values':values},
                'predicted_class':label,'top3':[{'class':label,'score':0.99}],'bottom_score':0})
            if label=='through_hole': cylinder_indices.append(index)
        raw={'source_filename':path.name,'source_sha256':geometry['source']['sha256'],'engine':{},
             'faces':predicted,'features':[{'id':'P0001','class':'through_hole','aagnet_face_indices':cylinder_indices}],
             'graph_edges':[[],[]],'comparison':'reference labels must never be used'}
        return geometry,shape,raw

    def cut_hole(self,solid,x,y,z,radius,height):
        """在指定实体上沿 +Z 方向布尔切除一个圆柱孔。"""
        cutter=BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x,y,z),gp_Dir(0,0,1)),radius,height).Shape()
        return BRepAlgoAPI_Cut(solid,cutter).Shape()

    # --- 简单孔分组拆分、内外壁判定与局部残壁保守降级 ---

    def test_parallel_holes_are_split_and_original_prediction_is_unchanged(self):
        solid=BRepPrimAPI_MakeBox(30,30,10).Shape()
        for x in (8,22): solid=self.cut_hole(solid,x,15,-1,3,12)
        geometry,shape,raw=self.fixture(solid); saved=copy.deepcopy(raw)
        geometry['manufacturing']={'features':'poisoned reference must not be read'}
        out=constrain(geometry,shape,raw)
        holes=[f for f in out['features'] if f['class']=='through_hole']
        self.assertEqual(len(holes),2)
        self.assertTrue(all(f['status']=='geometry_checks_passed' for f in holes))
        self.assertEqual(raw,saved)
        self.assertFalse(out['constraints']['review_labels_used'])

    def test_coaxial_but_disconnected_blind_holes_stay_separate(self):
        solid=BRepPrimAPI_MakeBox(30,30,30).Shape()
        for z in (-1,20): solid=self.cut_hole(solid,15,15,z,3,11)
        geometry,shape,raw=self.fixture(solid)
        out=constrain(geometry,shape,raw)
        holes=[f for f in out['features'] if f['class']=='blind_hole']
        self.assertEqual(len(holes),2)
        self.assertTrue(all(f['status']=='geometry_checks_passed' for f in holes))
        self.assertTrue(all(len(f['geometry_face_ids'])>=2 for f in holes)) # includes the verified disk bottom

    def test_outer_cylinder_is_rejected_as_hole_without_inventing_flange(self):
        geometry,shape,raw=self.fixture(BRepPrimAPI_MakeCylinder(5,10).Shape())
        out=constrain(geometry,shape,raw)
        self.assertEqual(len(out['features']),1)
        self.assertEqual(out['features'][0]['class'],'external_cylinder')
        self.assertEqual(out['features'][0]['status'],'hole_label_rejected')
        self.assertTrue(out['features'][0]['review_required'])
        self.assertEqual(out['features'][0]['source_proposal_ids'],['P0001'])

    def test_surface_orientation_requires_agreement_with_material_probes(self):
        solid=self.cut_hole(BRepPrimAPI_MakeBox(30,30,10).Shape(),15,15,-1,3,12)
        geometry,shape,_=self.fixture(solid)
        wall=next(f for f in geometry['faces'] if f['surface_type']=='Cylinder')
        face=TopoDS.Face_s(mapped(shape,TopAbs_FACE).FindKey(wall['id']))
        self.assertEqual(cylindrical_side(face,wall,shape)['classification'],'inner')
        wrong=copy.deepcopy(wall); wrong['orientation']='TopAbs_FORWARD'
        self.assertEqual(cylindrical_side(face,wrong,shape)['classification'],'unknown')

    def test_counterbore_segments_are_not_accepted_as_independent_complete_holes(self):
        solid=BRepPrimAPI_MakeBox(30,30,20).Shape()
        for r,z,h in ((3,-1,22),(5,12,10)): solid=self.cut_hole(solid,15,15,z,r,h)
        geometry,shape,raw=self.fixture(solid)
        out=constrain(geometry,shape,raw)
        self.assertEqual(len(out['features']),2)
        self.assertTrue(all(f['status']=='needs_review' for f in out['features']))
        self.assertTrue(all('coaxial_diameter_step_requires_compound_feature_review' in f['issues'] for f in out['features']))

    def test_partial_wall_remains_reviewable_even_if_group_is_recovered(self):
        box=BRepPrimAPI_MakeBox(30,10,10).Shape()
        cutter=BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(15,-1,5.4),gp_Dir(0,1,0)),1.65,12).Shape()
        step=BRepPrimAPI_MakeBox(gp_Pnt(0,8.5,6),30,2.5,5).Shape()
        geometry,shape,raw=self.fixture(BRepAlgoAPI_Cut(BRepAlgoAPI_Cut(box,cutter).Shape(),step).Shape())
        out=constrain(geometry,shape,raw)
        holes=[f for f in out['features'] if f['class']=='through_hole']
        self.assertEqual(len(holes),1)
        self.assertEqual(holes[0]['status'],'needs_review')
        self.assertIsNone(holes[0]['geometry']['depth_mm'])

    def test_axis_compatibility_is_invariant_to_direction_and_rejects_radius_change(self):
        def rec(point,direction,r=3):
            return {'surface_type':'Cylinder','geometry':{'axis_point_mm':point,'axis_direction':direction,'radius_mm':r}}
        a=rec([0,0,0],[0,0,1])
        self.assertTrue(same_cylinder(a,rec([0,0,10],[0,0,-1])))
        self.assertFalse(same_cylinder(a,rec([1,0,0],[0,0,1])))
        self.assertFalse(same_cylinder(a,rec([0,0,0],[0,0,1],5)))

    # --- 复合孔（沉头孔、开口沉头孔、钻尖盲孔、多级台阶孔）几何发现与弃权 ---

    def test_compound_counterbore_is_discovered_without_neural_or_review_labels(self):
        solid=BRepPrimAPI_MakeBox(30,30,20).Shape()
        for r,z,h in ((3,-1,22),(5,12,10)): solid=self.cut_hole(solid,15,15,z,r,h)
        geometry,shape,raw=self.fixture(solid)
        raw['features']=[]
        raw['source_filename']='unseen-name.step'
        for f in raw['faces']: f['predicted_class']='stock'
        geometry['manufacturing']={'features':'do not read these answers'}
        out=constrain(geometry,shape,raw,compound_holes=True)
        holes=[f for f in out['features'] if f['class']=='counterbore']
        self.assertEqual(len(holes),1)
        f=holes[0];g=f['geometry']
        self.assertEqual(f['status'],'geometry_checks_passed')
        self.assertAlmostEqual(g['counterbore_diameter_mm'],10)
        self.assertAlmostEqual(g['counterbore_depth_mm'],8)
        self.assertAlmostEqual(g['pilot_diameter_mm'],6)
        self.assertAlmostEqual(g['pilot_segment_length_mm'],12)
        self.assertIsNone(f['design_tolerances'])
        self.assertEqual(set(f['geometry_face_ids']),{i for ids in f['component_roles'].values() for i in ids})

    def test_two_open_counterbores_share_floor_context_without_owning_it(self):
        solid=BRepPrimAPI_MakeBox(30,40,20).Shape()
        for y in (10,30):
            for r,z,h in ((3,-1,22),(5,12,10)): solid=self.cut_hole(solid,4,y,z,r,h)
        # Connect the recess floors by a shallow side strip without cutting the
        # full small-hole walls: both reliefs now touch the SAME floor face.
        strip=BRepPrimAPI_MakeBox(gp_Pnt(-1,0,12),1.5,40,10).Shape()
        solid=BRepAlgoAPI_Cut(solid,strip).Shape()
        unified=ShapeUpgrade_UnifySameDomain(solid,True,True,False)
        unified.Build(); solid=unified.Shape()
        geometry,shape,raw=self.fixture(solid)
        out=constrain(geometry,shape,raw,compound_holes=True)
        holes=[f for f in out['features'] if f['class']=='open_counterbore']
        self.assertEqual(len(holes),2)
        self.assertEqual(holes[0]['context_face_ids'],holes[1]['context_face_ids'])
        self.assertFalse(set(holes[0]['geometry_face_ids']) & set(holes[1]['geometry_face_ids']))
        for f in holes:
            self.assertEqual(f['status'],'geometry_checks_passed')
            self.assertTrue(set(f['context_face_ids']).isdisjoint(f['geometry_face_ids']))
            self.assertAlmostEqual(f['geometry']['counterbore_depth_mm'],8)

    def drill_bottom_solid(self,angle=118,stepped=False):
        """构造带指定钻尖顶角的盲孔实体（可选顶部叠加沉头台阶），返回实体与钻尖锥高。"""
        import math
        radius=2.5; height=radius/math.tan(math.radians(angle/2))
        cylinder=BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(15,15,15),gp_Dir(0,0,1)),radius,16).Shape()
        cone=BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(15,15,15-height),gp_Dir(0,0,1)),0,radius,height).Shape()
        solid=BRepAlgoAPI_Cut(BRepPrimAPI_MakeBox(30,30,30).Shape(),BRepAlgoAPI_Fuse(cylinder,cone).Shape()).Shape()
        if stepped: solid=self.cut_hole(solid,15,15,25,5,10)
        return solid,height

    def test_drill_bottom_discovers_complete_tip_and_measures_angle(self):
        for angle in (90,118):
            with self.subTest(angle=angle):
                solid,height=self.drill_bottom_solid(angle)
                geometry,shape,raw=self.fixture(solid)
                for f in raw['faces']:
                    if f['signature']['kind'].startswith('Cone:'): f['predicted_class']='chamfer'
                out=constrain(geometry,shape,raw,compound_holes=True)
                holes=[f for f in out['features'] if f['class']=='drill_point_blind_hole']
                self.assertEqual(len(holes),1)
                self.assertEqual(holes[0]['broad_class'],'blind_hole')
                self.assertEqual(holes[0]['status'],'geometry_checks_passed')
                g=holes[0]['geometry']
                self.assertAlmostEqual(g['drill_point_angle_deg'],angle)
                self.assertAlmostEqual(g['cylindrical_depth_mm'],15)
                self.assertAlmostEqual(g['drill_point_height_mm'],height)
                self.assertAlmostEqual(g['total_depth_to_tip_mm'],15+height)

    def test_mouth_countersink_is_not_mistaken_for_drill_bottom(self):
        solid=self.cut_hole(BRepPrimAPI_MakeBox(30,30,20).Shape(),15,15,-1,3,22)
        cone=BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(15,15,17),gp_Dir(0,0,1)),3,6,3).Shape()
        geometry,shape,raw=self.fixture(BRepAlgoAPI_Cut(solid,cone).Shape())
        out=constrain(geometry,shape,raw,compound_holes=True)
        self.assertFalse(any(f['class']=='drill_point_blind_hole' for f in out['features']))

    def test_three_step_bore_overlapping_subpatterns_remain_reviewable(self):
        solid=BRepPrimAPI_MakeBox(30,30,30).Shape()
        for r,z,h in ((2,-1,32),(4,10,22),(6,20,12)): solid=self.cut_hole(solid,15,15,z,r,h)
        geometry,shape,raw=self.fixture(solid)
        out=constrain(geometry,shape,raw,compound_holes=True)
        self.assertTrue(out['constraints']['compound_discovery']['ambiguous_owned_face_ids'])
        self.assertFalse(any(f['class']=='counterbore' for f in out['features']))
        self.assertTrue(all(f['status']=='needs_review' for f in out['features']))

    def test_counterbore_with_drill_bottom_is_not_reported_as_simple_subfeature(self):
        solid,_=self.drill_bottom_solid(stepped=True)
        geometry,shape,raw=self.fixture(solid)
        out=constrain(geometry,shape,raw,compound_holes=True)
        self.assertFalse(any(f['class'] in ('counterbore','drill_point_blind_hole') for f in out['features']))
        self.assertTrue(out['constraints']['compound_discovery']['rejected_reason_counts']['drill_bottom_with_diameter_steps_not_supported'])

    def test_batch_review_keeps_stepped_drill_tip_and_shoulder_together(self):
        from production_features import inspect_bores
        solid,height=self.drill_bottom_solid(stepped=True)
        geometry,shape,_=self.fixture(solid)
        groups=inspect_bores(geometry,shape)
        self.assertEqual([g['type'] for g in groups],['stepped_drill_point_blind_hole'])
        g=groups[0]['geometry']
        self.assertAlmostEqual(g['total_axial_depth_mm'],15+height)
        self.assertEqual(len(g['segments']),2)
        self.assertIn(0.0,g['cones'][0]['diameters_mm'])

    def test_nominal_void_check_rejects_material_obstruction(self):
        from aagnet.compound import assert_void
        solid=BRepPrimAPI_MakeBox(10,10,10).Shape()
        tool=BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(5,5,-1),gp_Dir(0,0,1)),2,12).Shape()
        with self.assertRaisesRegex(ValueError,'Material obstructs'):
            assert_void(solid,tool,100)


class EdgeFinishingTests(unittest.TestCase):
    """验证内/外圆角与平面/圆锥倒角的纯几何发现、刚体旋转不变性、分片合并与抗干扰弃权。"""

    fixture=GeometryConstraintTests.fixture
    cut_hole=GeometryConstraintTests.cut_hole
    drill_bottom_solid=GeometryConstraintTests.drill_bottom_solid

    def edge_at(self,shape,x,y):
        """查找实体上位于 `(x, y)` 坐标处的竖直直线棱边，用于施加圆角或倒角。"""
        edges=mapped(shape,TopAbs_EDGE)
        for i in range(1,edges.Extent()+1):
            e=TopoDS.Edge_s(edges.FindKey(i));c=BRepAdaptor_Curve(e)
            if c.GetType().name!='GeomAbs_Line':continue
            a,b=c.Value(c.FirstParameter()),c.Value(c.LastParameter())
            if all(abs(q.X()-x)<1e-6 and abs(q.Y()-y)<1e-6 for q in (a,b)) and abs(a.Z()-b.Z())>1:
                return e
        self.fail('Requested vertical construction edge missing')

    def rounded_box(self):
        """构造 20×20×20 方块并在 `(0, 0)` 竖直棱边施加 R2 外圆角。"""
        solid=BRepPrimAPI_MakeBox(20,20,20).Shape()
        builder=BRepFilletAPI_MakeFillet(solid);builder.Add(2,self.edge_at(solid,0,0));builder.Build()
        self.assertTrue(builder.IsDone());return builder.Shape()

    def beveled_box(self,unequal=False,two=False):
        """构造 20×20×20 方块并施加等距/不等距、单边或双边平面倒角。"""
        solid=BRepPrimAPI_MakeBox(20,20,20).Shape();edge=self.edge_at(solid,0,0)
        builder=BRepFilletAPI_MakeChamfer(solid)
        if unequal:
            faces=mapped(solid,TopAbs_FACE)
            face=next(TopoDS.Face_s(faces.FindKey(i)) for i in range(1,faces.Extent()+1)
                      if mapped(faces.FindKey(i),TopAbs_EDGE).Contains(edge))
            builder.Add(1.,2.,edge,face)
        else:builder.Add(2.,edge)
        if two:builder.Add(2.,self.edge_at(solid,20,0))
        builder.Build();self.assertTrue(builder.IsDone());return builder.Shape()

    def run_finishing(self,solid):
        """清空神经预测并注入有毒参考字段后运行约束引擎，仅返回发现的圆角/倒角特征。"""
        geometry,shape,raw=self.fixture(solid)
        # Neither neural classes nor human reviews provide the answer.
        raw['features']=[]
        for f in raw['faces']:f['predicted_class']='stock'
        geometry['manufacturing']={'features':'poisoned human answers'}
        saved=copy.deepcopy(raw)
        out=constrain(geometry,shape,raw,compound_holes=True,edge_finishing=True)
        self.assertEqual(raw,saved)
        self.assertFalse(out['constraints']['edge_finishing_discovery']['reference_labels_used'])
        return [f for f in out['features'] if f.get('structure_type') in ('internal_fillet','external_fillet','planar_chamfer','conical_chamfer')]

    # --- 内/外圆角几何判定与姿态旋转不变性 ---

    def test_external_round_requires_two_tangent_supports(self):
        features=self.run_finishing(self.rounded_box())
        rounds=[f for f in features if f['class']=='external_fillet']
        self.assertEqual(len(rounds),1)
        f=rounds[0];self.assertAlmostEqual(f['geometry']['radius_mm'],2)
        self.assertAlmostEqual(f['geometry']['angular_sweep_deg'],90)
        self.assertEqual(len(f['context_face_ids']),2)
        self.assertIsNone(f['design_tolerances'])

    def test_detection_is_invariant_to_world_axis_rotation(self):
        from OCP.gp import gp_Trsf,gp_Ax1
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
        transform=gp_Trsf();transform.SetRotation(gp_Ax1(gp_Pnt(3,5,7),gp_Dir(.3,.4,.5)),.7)
        for solid,kind in [(self.rounded_box(),'external_fillet'),(self.beveled_box(),'planar_chamfer')]:
            with self.subTest(kind=kind):
                rotated=BRepBuilderAPI_Transform(solid,transform,True).Shape()
                features=[f for f in self.run_finishing(rotated) if f['class']==kind]
                self.assertEqual(len(features),1)
                self.assertAlmostEqual(features[0]['geometry']['radius_mm' if kind=='external_fillet' else 'c_size_mm'],2)

    def test_concave_round_is_classified_inner(self):
        solid=BRepAlgoAPI_Cut(BRepPrimAPI_MakeBox(30,30,10).Shape(),BRepPrimAPI_MakeBox(gp_Pnt(10,10,-1),21,21,12).Shape()).Shape()
        builder=BRepFilletAPI_MakeFillet(solid);builder.Add(3,self.edge_at(solid,10,10));builder.Build()
        self.assertTrue(builder.IsDone())
        rounds=[f for f in self.run_finishing(builder.Shape()) if f['class']=='internal_fillet']
        self.assertEqual(len(rounds),1);self.assertAlmostEqual(rounds[0]['geometry']['radius_mm'],3)

    def test_full_cylinder_and_non_tangent_open_notch_are_not_rounds(self):
        self.assertEqual(self.run_finishing(BRepPrimAPI_MakeCylinder(5,20).Shape()),[])
        for x in (0,-1):
            with self.subTest(center_x=x):
                solid=self.cut_hole(BRepPrimAPI_MakeBox(20,20,10).Shape(),x,10,-1,4,12)
                self.assertFalse(any(f['class'].endswith('fillet') for f in self.run_finishing(solid)))

    # --- 平面倒角与圆锥倒角识别及非倒角几何防误判 ---

    def test_equal_planar_chamfer_measures_c_and_keeps_distinct_edges_separate(self):
        for two in (False,True):
            features=[f for f in self.run_finishing(self.beveled_box(two=two)) if f['class']=='planar_chamfer']
            self.assertEqual(len(features),2 if two else 1)
            for f in features:
                self.assertAlmostEqual(f['geometry']['c_size_mm'],2)
                self.assertAlmostEqual(f['geometry']['angle_to_support_a_deg'],45)
                self.assertEqual(len(f['geometry_face_ids']),1)

    def test_unequal_planar_chamfer_does_not_invent_c_size(self):
        features=[f for f in self.run_finishing(self.beveled_box(unequal=True)) if f['class']=='planar_chamfer']
        self.assertEqual(len(features),1);g=features[0]['geometry']
        self.assertIsNone(g['c_size_mm'])
        for a,b in zip(sorted([g['setback_a_mm'],g['setback_b_mm']]),[1,2]):self.assertAlmostEqual(a,b)

    def test_stock_face_between_two_small_chamfers_is_not_another_chamfer(self):
        features=self.run_finishing(self.beveled_box(two=True))
        self.assertEqual(len(features),2)
        self.assertTrue(all(f['geometry']['c_size_mm']<3 for f in features))

    def test_cone_frustum_without_matching_cylinder_is_not_a_chamfer(self):
        self.assertEqual(self.run_finishing(BRepPrimAPI_MakeCone(8,5,10).Shape()),[])

    def test_drill_tip_remains_blind_hole_not_chamfer(self):
        solid,_=self.drill_bottom_solid()
        self.assertEqual(self.run_finishing(solid),[])

    # --- 分片圆角/倒角合并与被孔打断时的保守弃权 ---

    def test_round_split_into_two_cylindrical_patches_is_one_feature(self):
        import math
        solid=self.rounded_box();faces=mapped(solid,TopAbs_FACE)
        face=next(TopoDS.Face_s(faces.FindKey(i)) for i in range(1,faces.Extent()+1)
                  if BRepAdaptor_Surface(TopoDS.Face_s(faces.FindKey(i))).GetType().name=='GeomAbs_Cylinder')
        q=2-math.sqrt(2)
        splitter=BRepFeat_SplitShape(solid)
        splitter.Add(BRepBuilderAPI_MakeEdge(gp_Pnt(q,q,0),gp_Pnt(q,q,20)).Edge(),face)
        splitter.Build();self.assertTrue(splitter.IsDone())
        features=self.run_finishing(splitter.Shape())
        rounds=[f for f in features if f['class']=='external_fillet']
        self.assertEqual(len(rounds),1);self.assertEqual(len(rounds[0]['geometry_face_ids']),2)

    def test_coplanar_split_chamfer_is_one_feature(self):
        solid=self.beveled_box();faces=mapped(solid,TopAbs_FACE)
        face=next(TopoDS.Face_s(faces.FindKey(i)) for i in range(1,faces.Extent()+1)
                  if abs(BRepAdaptor_Surface(TopoDS.Face_s(faces.FindKey(i))).Plane().Axis().Direction().Z())<1e-5
                  and abs(BRepAdaptor_Surface(TopoDS.Face_s(faces.FindKey(i))).Plane().Axis().Direction().X())>.1
                  and abs(BRepAdaptor_Surface(TopoDS.Face_s(faces.FindKey(i))).Plane().Axis().Direction().Y())>.1)
        splitter=BRepFeat_SplitShape(solid)
        splitter.Add(BRepBuilderAPI_MakeEdge(gp_Pnt(0,2,10),gp_Pnt(2,0,10)).Edge(),face)
        splitter.Build();self.assertTrue(splitter.IsDone())
        features=[f for f in self.run_finishing(splitter.Shape()) if f['class']=='planar_chamfer']
        self.assertEqual(len(features),1);self.assertEqual(len(features[0]['geometry_face_ids']),2)

    def test_hole_interrupting_bevel_core_keeps_it_unverified(self):
        cutter=BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-1,-1,10),gp_Dir(1,1,0)),.3,8).Shape()
        solid=BRepAlgoAPI_Cut(self.beveled_box(),cutter).Shape()
        self.assertFalse(any(f['class']=='planar_chamfer' for f in self.run_finishing(solid)))

    def test_conical_strip_halves_are_merged_and_tip_angle_is_not_chamfer_angle(self):
        import math
        tools=[]
        for x in (1,-1):
            frame=gp_Ax2(gp_Pnt(10,10,-1),gp_Dir(0,0,1),gp_Dir(x,0,0))
            cylinder=BRepPrimAPI_MakeCylinder(frame,3,22,math.pi).Shape()
            frame=gp_Ax2(gp_Pnt(10,10,19.5),gp_Dir(0,0,1),gp_Dir(x,0,0))
            cone=BRepPrimAPI_MakeCone(frame,3,3.5,.5,math.pi).Shape()
            tools.append(BRepAlgoAPI_Fuse(cylinder,cone).Shape())
        solid=BRepAlgoAPI_Cut(BRepPrimAPI_MakeBox(20,20,20).Shape(),BRepAlgoAPI_Fuse(*tools).Shape()).Shape()
        features=[f for f in self.run_finishing(solid) if f['class']=='conical_chamfer']
        self.assertEqual(len(features),1);self.assertEqual(len(features[0]['geometry_face_ids']),2)
        g=features[0]['geometry'];self.assertAlmostEqual(g['c_size_mm'],.5)
        self.assertAlmostEqual(g['chamfer_angle_deg'],45);self.assertAlmostEqual(g['cone_included_angle_deg'],90)


if __name__=='__main__':
    unittest.main()
