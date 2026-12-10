"""Regression checks for experiment mapping, scoring scope and baseline decoder."""
import unittest
import numpy as np
from aagnet.evaluate import unique_mapping,metrics,CLASS_MAP
from aagnet.infer import proposals_from_logits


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


if __name__=='__main__':
    unittest.main()
