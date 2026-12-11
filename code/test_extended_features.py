"""Known CAD constructions exercise whole assemblies, dimensions and abstention."""
import copy
import math
import unittest

from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeCone
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.gp import gp_Pnt, gp_Ax1, gp_Ax2, gp_Dir, gp_Trsf, gp_Vec
from aagnet.refine import constrain
from aagnet.bores import BORE_TYPES
from aagnet.prismatic import PRISMATIC_TYPES, discover
import test_aagnet as fixtures


class ExtendedFeatureTests(unittest.TestCase):
    fixture=fixtures.GeometryConstraintTests.fixture
    cut_hole=fixtures.GeometryConstraintTests.cut_hole
    drill_bottom_solid=fixtures.GeometryConstraintTests.drill_bottom_solid

    def recognize(self,solid):
        data,shape,raw=self.fixture(solid)
        raw['features']=[]
        for f in raw['faces']:f['predicted_class']='stock'
        data['manufacturing']={'features':'poison: do not use reference answers'}
        before=copy.deepcopy(raw)
        out=constrain(data,shape,raw,extended_features=True)
        self.assertEqual(raw,before)
        owned=[i for f in out['features'] for i in f['geometry_face_ids']]
        self.assertEqual(len(owned),len(set(owned)))
        self.assertTrue(all(f['design_tolerances'] is None for f in out['features'] if f['status']=='geometry_checks_passed'))
        return out

    def features(self,solid,kind):
        return [f for f in self.recognize(solid)['features'] if f['class']==kind]

    def cut_box(self,solid,p,size):
        return BRepAlgoAPI_Cut(solid,BRepPrimAPI_MakeBox(gp_Pnt(*p),*size).Shape()).Shape()

    def stock(self):return BRepPrimAPI_MakeBox(40,40,20).Shape()

    def unify(self,solid):
        u=ShapeUpgrade_UnifySameDomain(solid,True,True,False);u.Build();return u.Shape()

    def test_three_diameter_through_bore_has_one_assembly(self):
        solid=BRepPrimAPI_MakeBox(40,40,30).Shape()
        for r,z,h in ((2,-1,32),(4,10,22),(6,20,12)):
            solid=self.cut_hole(solid,20,20,z,r,h)
        fs=self.features(solid,'multi_step_through_hole')
        self.assertEqual(len(fs),1)
        g=fs[0]['geometry'];self.assertEqual([s['diameter_mm'] for s in g['segments']],[4,8,12])
        for s in g['segments']:self.assertAlmostEqual(s['length_mm'],10)
        self.assertAlmostEqual(g['total_axial_depth_mm'],30)
        self.assertEqual(len(fs[0]['component_roles']['shoulders']),2)

    def test_counterbore_with_drill_tip_is_one_blind_assembly(self):
        solid,h=self.drill_bottom_solid(stepped=True)
        fs=self.features(solid,'stepped_drill_point_blind_hole')
        self.assertEqual(len(fs),1);g=fs[0]['geometry']
        self.assertAlmostEqual(g['total_axial_depth_mm'],15+h)
        self.assertAlmostEqual(g['cones'][0]['included_angle_deg'],118)
        self.assertEqual(len(g['segments']),2)
        self.assertEqual({e['kind'] for e in g['ends']},{'open','drill_point'})

    def test_two_diameter_flat_bottom_bore(self):
        solid=self.stock()
        for r,z,h in ((3,4,18),(6,12,10)):solid=self.cut_hole(solid,20,20,z,r,h)
        fs=self.features(solid,'multi_step_flat_bottom_blind_hole')
        self.assertEqual(len(fs),1)
        self.assertAlmostEqual(fs[0]['geometry']['total_axial_depth_mm'],16)
        self.assertEqual(len(fs[0]['component_roles']['flat_bottom']),1)

    def countersunk(self,blind=False):
        solid=self.cut_hole(self.stock(),20,20,4 if blind else -1,3,22)
        cone=BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(20,20,17),gp_Dir(0,0,1)),3,6,3).Shape()
        return BRepAlgoAPI_Cut(solid,cone).Shape()

    def test_full_countersunk_through_hole_measures_both_parts(self):
        fs=self.features(self.countersunk(),'countersunk_through_hole')
        self.assertEqual(len(fs),1);g=fs[0]['geometry']
        self.assertAlmostEqual(g['segments'][0]['diameter_mm'],6)
        self.assertAlmostEqual(g['cones'][0]['axial_length_mm'],3)
        self.assertAlmostEqual(g['cones'][0]['included_angle_deg'],90)
        self.assertEqual(len(fs[0]['component_roles']['conical_faces']),1)

    def test_countersunk_flat_bottom_blind_hole(self):
        fs=self.features(self.countersunk(True),'countersunk_blind_hole')
        self.assertEqual(len(fs),1)
        self.assertEqual({e['kind'] for e in fs[0]['geometry']['ends']},{'countersunk_open','flat_bottom'})

    def test_external_frustum_and_two_separated_coaxial_holes_not_assemblies(self):
        solid=self.stock()
        for z in (-1,15):solid=self.cut_hole(solid,20,20,z,3,6)
        self.assertFalse(any(f['class'] in BORE_TYPES for f in self.recognize(solid)['features']))
        cone=BRepPrimAPI_MakeCone(8,4,10).Shape()
        self.assertFalse(any(f['class'] in BORE_TYPES for f in self.recognize(cone)['features']))

    def test_intersecting_through_bores_keep_distinct_axes_and_diameters(self):
        solid=BRepPrimAPI_MakeBox(30,30,30).Shape()
        for p,d,r in (((15,15,-1),(0,0,1),3),((-1,15,15),(1,0,0),4)):
            tool=BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*p),gp_Dir(*d)),r,32).Shape()
            solid=BRepAlgoAPI_Cut(solid,tool).Shape()
        fs=self.features(solid,'intersecting_hole_network')
        self.assertEqual(len(fs),1)
        self.assertEqual(sorted(g['diameter_mm'] for g in fs[0]['geometry']['bores']),[6,8])
        self.assertEqual(len(fs[0]['component_roles']),2)

    def test_parallel_or_tangent_holes_are_not_crossing_network(self):
        solid=self.stock()
        for x in (14,20):solid=self.cut_hole(solid,x,20,-1,3,22)
        self.assertFalse(self.features(solid,'intersecting_hole_network'))

    def test_rectangular_pocket_dimensions_and_exact_membership(self):
        solid=self.cut_box(self.stock(),(10,12,14),(20,16,8))
        fs=self.features(solid,'rectangular_pocket')
        self.assertEqual(len(fs),1);g=fs[0]['geometry']
        self.assertAlmostEqual(g['depth_mm'],6)
        self.assertAlmostEqual(g['rectangular_dimensions']['length_mm'],20)
        self.assertAlmostEqual(g['rectangular_dimensions']['width_mm'],16)
        self.assertEqual(len(fs[0]['geometry_face_ids']),5)

    def test_rectangular_through_slot_is_not_flat_bottom(self):
        solid=self.cut_box(self.stock(),(10,12,-1),(20,16,22))
        fs=self.features(solid,'rectangular_through_slot')
        self.assertEqual(len(fs),1);g=fs[0]['geometry']
        self.assertAlmostEqual(g['length_mm'],20);self.assertAlmostEqual(g['width_mm'],16)
        self.assertAlmostEqual(g['through_depth_mm'],20)
        self.assertEqual(len(fs[0]['geometry_face_ids']),4)

    def test_open_step_and_open_ended_blind_slot(self):
        for p,size,walls in (((-1,-1,14),(21,42,8),1),((10,-1,14),(20,42,8),2)):
            with self.subTest(walls=walls):
                fs=self.features(self.cut_box(self.stock(),p,size),'open_rectangular_step' if walls==1 else 'rectangular_through_slot')
                self.assertEqual(len(fs),1)
                if walls==1:
                    self.assertIsNone(fs[0]['geometry']['depth_mm'])
                    self.assertEqual(sorted(v['depth_mm'] for v in fs[0]['geometry']['orientation_alternatives']),[6,20])
                else:
                    # It is also a through channel along its open ends. Retain
                    # the blind-slot view for a future machining setup choice.
                    views=fs[0]['geometry']['alternative_step_views']
                    self.assertTrue(any(close['depth_mm']==6 for close in views))

    def test_open_ended_three_wall_through_slot(self):
        fs=self.features(self.cut_box(self.stock(),(10,10,-1),(20,32,22)),'rectangular_through_slot')
        self.assertEqual(len(fs),1)
        self.assertEqual(len(fs[0]['component_roles']['walls']),3)
        self.assertAlmostEqual(fs[0]['geometry']['width_mm'],20)

    def test_disconnected_stock_does_not_pass_single_solid_rules(self):
        out=self.recognize(self.cut_box(self.stock(),(10,-1,-1),(20,42,22)))
        self.assertFalse(any(f['status']=='geometry_checks_passed' for f in out['features']))

    def test_crossing_bore_with_open_notch_not_accepted_as_network(self):
        solid=BRepPrimAPI_MakeBox(30,30,30).Shape()
        for p,d,r in (((15,15,-1),(0,0,1),3),((-1,15,15),(1,0,0),4)):
            tool=BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*p),gp_Dir(*d)),r,32).Shape()
            solid=BRepAlgoAPI_Cut(solid,tool).Shape()
        solid=self.cut_box(solid,(14,-1,20),(2,17,12))
        self.assertFalse(self.features(solid,'intersecting_hole_network'))

    def test_polygonal_pocket_uses_floor_not_bounding_box(self):
        solid=self.stock()
        solid=self.cut_box(solid,(8,8,14),(24,10,8))
        solid=self.cut_box(solid,(8,8,14),(10,24,8))
        fs=self.features(self.unify(solid),'prismatic_pocket')
        self.assertEqual(len(fs),1)
        self.assertAlmostEqual(fs[0]['geometry']['floor_area_mm2'],380)
        self.assertIsNone(fs[0]['geometry']['rectangular_dimensions'])

    def test_multilevel_cavity_retains_cells_and_different_depths(self):
        solid=self.cut_box(self.stock(),(6,6,14),(28,28,8))
        solid=self.cut_box(solid,(12,12,8),(16,16,14))
        fs=self.features(solid,'complex_prismatic_cavity')
        self.assertEqual(len(fs),1)
        self.assertEqual(len(fs[0]['geometry']['cells']),2)
        self.assertEqual(len(fs[0]['component_roles']['floors']),2)

    def test_plain_stock_and_external_boss_are_not_closed_pockets(self):
        self.assertFalse(any(f['class'] in PRISMATIC_TYPES for f in self.recognize(self.stock())['features']))
        boss=BRepPrimAPI_MakeBox(gp_Pnt(10,10,20),20,20,6).Shape()
        out=self.recognize(BRepAlgoAPI_Fuse(self.stock(),boss).Shape())
        self.assertFalse(any(f['class'] in ('rectangular_pocket','rectangular_through_slot') for f in out['features']))

    def test_cavity_with_cross_drilled_wall_remains_reviewable(self):
        solid=self.cut_box(self.stock(),(10,12,14),(20,16,8))
        cutter=BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-1,20,17),gp_Dir(1,0,0)),2,42).Shape()
        self.assertFalse(self.features(BRepAlgoAPI_Cut(solid,cutter).Shape(),'rectangular_pocket'))

    def test_excluded_wall_cannot_be_partly_stolen(self):
        solid=self.cut_box(self.stock(),(10,12,14),(20,16,8))
        data,shape,raw=self.fixture(solid)
        found,_=discover(data,shape)
        wall=next(f for f in found if f['type']=='rectangular_pocket')['component_roles']['walls'][0]
        found,_=discover(data,shape,{wall})
        self.assertFalse(any(wall in f['face_ids'] for f in found))
        self.assertFalse(any(f['type']=='rectangular_pocket' for f in found))

    def test_rotated_translated_pocket_and_countersink_keep_dimensions(self):
        for solid,kind in ((self.cut_box(self.stock(),(10,12,14),(20,16,8)),'rectangular_pocket'),
                           (self.countersunk(),'countersunk_through_hole')):
            t=gp_Trsf();t.SetRotation(gp_Ax1(gp_Pnt(0,0,0),gp_Dir(1,2,3)),0.73)
            t.SetTranslationPart(gp_Vec(17,-26,9))
            fs=self.features(BRepBuilderAPI_Transform(solid,t,True).Shape(),kind)
            self.assertEqual(len(fs),1)
            key='depth_mm' if kind=='rectangular_pocket' else 'total_axial_depth_mm'
            self.assertAlmostEqual(fs[0]['geometry'][key],6 if kind=='rectangular_pocket' else 20)


if __name__=='__main__':unittest.main()
