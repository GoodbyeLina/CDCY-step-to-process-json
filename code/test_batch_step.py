from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import tempfile
import unittest

from batch_step import run_batch, sha256, json_read, run_stage


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='cdcy-batch-test-')
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.inputs, self.output, self.reviews = root/'input', root/'output', root/'reviews'
        self.inputs.mkdir(); self.reviews.mkdir()
        self.calls = []

    def model(self, name, text='valid'):
        path = self.inputs/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def worker(self, source, work, review, executable, pwsh, timeout):
        self.calls.append((source, review))
        if source.read_text() == 'broken':
            raise ValueError('invalid STEP test fixture')
        return {'source': {'sha256': sha256(source)}, 'shape_valid': True,
                'manufacturing': {'status': 'partial_feature_coverage',
                                  'features': [{'id': 'F1'}],
                                  'summary': {'feature_records': 1, 'validated_simple_features': 1, 'needs_review': 0},
                                  'face_mapping': {'unmapped_candidates': {}},
                                  'candidate_faces_not_grouped': {}, 'unlinked_pmi_labels': []},
                'pmi': {'status': 'not_found_by_xde', 'design_tolerances': None}}

    def run_batch(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            return run_batch(self.inputs, self.output, executable=Path('test.exe'), pwsh='test',
                             reviews=self.reviews, worker=self.worker, engine_key=kwargs.pop('engine_key', 'engine-1'), **kwargs)

    def test_recursive_names_failure_and_resume(self):
        self.model('a/part.STEP'); self.model('b/part.STEP'); self.model('a/part.stp')
        broken = self.model('broken.step', 'broken')
        self.model('ignore.txt')
        first = self.run_batch()
        self.assertEqual(first['counts']['processed'], 3)
        self.assertEqual(first['counts']['failed'], 1)
        self.assertTrue((self.output/'models/a/part.STEP.json').is_file())
        self.assertTrue((self.output/'models/b/part.STEP.json').is_file())
        self.assertTrue((self.output/'models/a/part.stp.json').is_file())
        second = self.run_batch()
        self.assertEqual(second['counts']['skipped'], 3)
        self.assertEqual(second['counts']['failed'], 1)
        broken.write_text('fixed')
        third = self.run_batch(retry_failed=True)
        self.assertEqual(third['counts']['processed'], 1)
        self.assertEqual(third['counts']['not_selected'], 3)
        self.assertEqual(third['counts']['failed'], 0)
        self.assertEqual(self.run_batch()['counts']['skipped'], 4)

    def test_source_review_engine_and_output_changes_invalidate_cache(self):
        source = self.model('part.step')
        self.run_batch()
        self.assertEqual(self.run_batch()['counts']['skipped'], 1)
        source.write_text('changed')
        self.assertEqual(self.run_batch()['counts']['processed'], 1)
        review = self.reviews/'part.step.review.json'
        review.write_text('{}')
        self.assertEqual(self.run_batch()['counts']['processed'], 1)
        self.assertEqual(self.calls[-1][1], review)
        review.write_text('{"changed":true}')
        self.assertEqual(self.run_batch()['counts']['processed'], 1)
        self.assertEqual(self.run_batch(engine_key='engine-2')['counts']['processed'], 1)
        result = self.output/'models/part.step.json'
        data = json_read(result); data['tampered'] = True
        import json
        result.write_text(json.dumps(data))
        self.assertEqual(self.run_batch(engine_key='engine-2')['counts']['processed'], 1)

    def test_failed_reprocessing_removes_only_our_old_output(self):
        source = self.model('part.step')
        self.run_batch()
        result = self.output/'models/part.step.json'
        self.assertTrue(result.is_file())
        source.write_text('broken')
        self.assertEqual(self.run_batch()['counts']['failed'], 1)
        self.assertFalse(result.exists())
        self.assertEqual(source.read_text(), 'broken')

    def test_unrelated_output_is_not_overwritten(self):
        self.model('part.step')
        unrelated = self.output/'models/part.step.json'
        unrelated.parent.mkdir(parents=True)
        unrelated.write_text('user document')
        result = self.run_batch()
        self.assertEqual(result['counts']['failed'], 1)
        self.assertEqual(unrelated.read_text(), 'user document')

    def test_missing_output_and_force_reprocess(self):
        self.model('part.step')
        self.run_batch()
        (self.output/'models/part.step.json').unlink()
        self.assertEqual(self.run_batch()['counts']['processed'], 1)
        self.assertEqual(self.run_batch(force=True)['counts']['processed'], 1)

    def test_only_selected_model_is_reprocessed(self):
        self.model('a.step'); self.model('b.step')
        self.run_batch()
        old_hash=sha256(self.output/'models/b.step.json')
        result=self.run_batch(only=['a.step'],engine_key='new-code')
        self.assertEqual(result['counts']['processed'],1)
        self.assertEqual(result['counts']['not_selected'],1)
        self.assertEqual(old_hash,sha256(self.output/'models/b.step.json'))
        with self.assertRaisesRegex(ValueError,'not found'):
            self.run_batch(only=['missing.step'])

    def test_interruption_preserves_prior_results_and_resumes(self):
        from unittest.mock import patch
        a = self.model('a.step'); b = self.model('b.step'); self.model('c.step')
        self.run_batch()
        a.write_text('changed a'); b.write_text('changed b')
        normal_worker = self.worker

        def interrupt(source, *args):
            if source.name == 'b.step':
                raise KeyboardInterrupt()
            return normal_worker(source, *args)

        with patch.object(self, 'worker', side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.run_batch()
        manifest = json_read(self.output/'batch-summary.json')
        self.assertEqual(manifest['status'], 'interrupted')
        self.assertEqual(len(manifest['items']), 3)
        resumed = self.run_batch()
        self.assertEqual(resumed['counts']['skipped'], 2)
        self.assertEqual(resumed['counts']['processed'], 1)

    def test_nonrecursive_and_input_root_binding(self):
        self.model('top.step'); self.model('nested/child.step')
        self.assertEqual(self.run_batch(recursive=False)['counts']['discovered'], 1)
        other = Path(self.temp.name)/'other'; other.mkdir()
        with self.assertRaisesRegex(ValueError, 'another batch'):
            run_batch(other, self.output, executable=Path('test.exe'), pwsh='test', engine_key='x')
        with self.assertRaisesRegex(ValueError, 'must not be'):
            run_batch(self.inputs, self.inputs, executable=Path('test.exe'), pwsh='test', engine_key='x')

    def test_worker_timeout_does_not_leave_process_running(self):
        import subprocess
        import sys
        with self.assertRaises(subprocess.TimeoutExpired):
            run_stage([sys.executable, '-c', 'import time; time.sleep(10)'],
                      self.inputs, Path(self.temp.name)/'timeout.log', 0.1)

    def test_atomic_write_retries_a_transient_windows_sharing_lock(self):
        from unittest.mock import patch
        from batch_step import json_write
        target=Path(self.temp.name)/'summary.json'
        original=Path.replace
        calls=[]
        def replace(path,destination):
            calls.append(1)
            if len(calls)==1:
                raise PermissionError('temporary reader lock')
            return original(path,destination)
        with patch.object(Path,'replace',replace), patch('batch_step.time.sleep'):
            json_write(target,{'complete':True})
        self.assertEqual(len(calls),2)
        self.assertEqual(json_read(target),{'complete':True})

    @unittest.skipUnless(os.name == 'nt' and os.environ.get('CDCY_TEST_ASITUS') == '1',
                         'Set CDCY_TEST_ASITUS=1 for installed Windows Analysis Situs integration')
    def test_powershell_51_and_7_real_pipeline(self):
        import shutil
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
        from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
        from OCP.IFSelect import IFSelect_RetDone
        writer = STEPControl_Writer()
        writer.Transfer(BRepPrimAPI_MakeCylinder(5, 20).Shape(), STEPControl_AsIs)
        self.assertEqual(writer.Write(str(self.inputs/'compat.step')), IFSelect_RetDone)
        (self.inputs/'invalid.stp').write_text('invalid STEP compatibility test')
        for shell_name in ('powershell', 'pwsh'):
            shell = shutil.which(shell_name)
            self.assertIsNotNone(shell)
            with self.subTest(shell=shell_name), redirect_stdout(io.StringIO()):
                result = run_batch(self.inputs, self.output, executable=Path('F:/Program Files/ASitus/asiExe.exe'),
                                   pwsh=shell, reviews=self.reviews, force=True, timeout=30,
                                   engine_key='real-powershell-compatibility')
                self.assertEqual(result['counts']['processed'], 1, result['items'])
                self.assertEqual(result['counts']['failed'], 1, result['items'])
                data = json_read(self.output/'models/compat.step.json')
                self.assertTrue(data['shape_valid'])
                self.assertEqual(data['manufacturing']['features'][0]['type'], 'cylindrical_shaft_segment')


if __name__ == '__main__':
    unittest.main()
