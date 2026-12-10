"""Regression checks for experiment mapping, scoring scope and baseline decoder."""
import unittest
import copy
from pathlib import Path
import tempfile
import numpy as np
from aagnet.evaluate import unique_mapping,metrics,CLASS_MAP
from aagnet.infer import proposals_from_logits
from aagnet.refine import constrain,cylindrical_side,same_cylinder
from extract_step import extract,read_pmi,mapped
from step_features import signature
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox,BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2,gp_Pnt,gp_Dir
from OCP.STEPControl import STEPControl_Writer,STEPControl_AsIs
from OCP.TopAbs import TopAbs_FACE
from OCP.TopoDS import TopoDS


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


if __name__=='__main__':
    unittest.main()
