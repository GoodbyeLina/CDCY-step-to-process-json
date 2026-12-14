"""待复核面检索与批次筛选逻辑单元测试。

覆盖模块：
- `review_lookup`：`review_faces` 待复核面集合去重与反向编号映射、`select` 候选零件筛选规则，
  以及缺失映射或重复/歧义面映射的显式异常拦截。
"""
import unittest

from review_lookup import review_faces, select


class ReviewLookupTests(unittest.TestCase):
    """验证待复核面归并、优先级筛选及异常面映射防护。"""

    def test_unique_face_union_and_reverse_numbering(self):
        data = {'manufacturing': {
            'features': [{'status': 'needs_review', 'face_ids': [1,2]},
                         {'status': 'needs_review', 'face_ids': [2]},
                         {'status': 'validated_simple_geometry', 'face_ids': [3]}],
            'face_mapping': {'analysis_situs_to_geometry': {'15': 1, '20': 2, '8': 3},
                             'unmapped_candidates': {'recognize-blends': [90,90]}},
            'candidate_faces_not_grouped': {'recognize-cavities': [2]}}}
        pending, missing, reverse = review_faces(data)
        self.assertEqual(pending, {15,20,90})
        self.assertFalse(missing)
        self.assertEqual(reverse, {1:15, 2:20, 3:8})

    def test_only_one_to_nine_faces_and_prefer_non_mirrors(self):
        rows = [{'relative': name, 'pending': set(range(size)), 'missing': set()}
                for name, size in [('a.step',0), ('b.step',10), ('c.step',2),
                                   ('d.step',1), ('镜向d.step',1), ('e.step',3)]]
        selected, eligible = select(rows, 3)
        self.assertEqual(eligible, 4)
        self.assertEqual([r['relative'] for r in selected], ['d.step','c.step','e.step'])

    def test_unknown_or_duplicate_face_mapping_is_not_silently_used(self):
        data = {'manufacturing': {'features': [{'status':'needs_review','face_ids':[2]}],
                'face_mapping': {'analysis_situs_to_geometry': {'15':1}},
                'candidate_faces_not_grouped': {}}}
        pending, missing, _ = review_faces(data)
        self.assertEqual(missing, {2})
        data['manufacturing']['face_mapping']['analysis_situs_to_geometry']['16'] = 1
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            review_faces(data)


if __name__ == '__main__':
    unittest.main()
