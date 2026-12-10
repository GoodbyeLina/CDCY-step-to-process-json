"""Regression checks for experiment mapping, scoring scope and baseline decoder."""
import unittest
import copy
from pathlib import Path
import tempfile
import numpy as np
from aagnet.evaluate import unique_mapping,metrics,CLASS_MAP
from aagnet.infer import proposals_from_logits
from aagnet.refine import constrain,cylindrical_side,same_cylinder
from aagnet.constrained_evaluate import compound_comparison,compound_metrics
from extract_step import extract,read_pmi,mapped
from step_features import signature
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut,BRepAlgoAPI_Fuse
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox,BRepPrimAPI_MakeCylinder,BRepPrimAPI_MakeCone
from OCP.gp import gp_Ax2,gp_Pnt,gp_Dir
from OCP.STEPControl import STEPControl_Writer,STEPControl_AsIs
from OCP.TopAbs import TopAbs_FACE
from OCP.TopoDS import TopoDS
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain


class AAGNetEvaluationTests(unittest.TestCase):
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
    def fixture(self,solid):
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
        cutter=BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x,y,z),gp_Dir(0,0,1)),radius,height).Shape()
        return BRepAlgoAPI_Cut(solid,cutter).Shape()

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

    def test_nominal_void_check_rejects_material_obstruction(self):
        from aagnet.compound import assert_void
        solid=BRepPrimAPI_MakeBox(10,10,10).Shape()
        tool=BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(5,5,-1),gp_Dir(0,0,1)),2,12).Shape()
        with self.assertRaisesRegex(ValueError,'Material obstructs'):
            assert_void(solid,tool,100)


if __name__=='__main__':
    unittest.main()
