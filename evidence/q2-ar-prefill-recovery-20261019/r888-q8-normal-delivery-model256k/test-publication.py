# SPDX-License-Identifier: MIT
"""Independent arithmetic witnesses and saved full-walk replay, CPU only."""
import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

H = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('normal_comparison_publication', H / 'publish-comparison.py')
subject = importlib.util.module_from_spec(spec)
spec.loader.exec_module(subject)
old = H.parent / 'r870-q8-weight-hint-model256k'
p = json.loads((old / 'window-plan.json').read_bytes())
root = old / p['label']
old_review = json.loads((root / 'independent-review.json').read_bytes())
strong = json.loads((root / 'strong-closure.json').read_bytes())
assert subject.sha(root / 'independent-review.json') == strong['artifact_hashes']['independent-review.json']


def sample():
    runs = copy.deepcopy(old_review['runs'])
    for run in runs:
        run['points'] = run['points'][:2]
        for point in run['points']:
            point.update(prefill_ns=9_000_000_000, decode_ns=9_000_000_000,
                         checkpoint_capture_ns=99_000_000_000, checkpoint_restore_ns=88_000_000_000)
    for run, ns in zip(runs[2:], [2_000_000, 1_000_000, 4_000_000, 6_000_000], strict=True):
        for point in run['points']:
            point.update(prefill_ns=ns, decode_ns=ns)
    return runs


class Publication(unittest.TestCase):
    def test_all128_saved_private_cells_match_original_review_without_a_new_normal_result(self):
        out = subject.summarize(old_review['runs'], p['depths'])
        subject.compare_saved_points(out, old_review['points'])
        self.assertEqual((out['contexts'], out['measured_frontiers'], out['warmup_frontiers']), (128, 512, 256))
        self.assertEqual(out['totals']['AR']['contexts_positive_both_pairs'], 128)

    def test_token_time_aggregation_excludes_warmups_and_checkpoint_ns(self):
        out = subject.summarize(sample(), [2048, 4096])
        row = out['points'][0]
        for phase, tokens in [('PP', 2048), ('AR', 128)]:
            self.assertEqual(row['control_' + phase + '_tps'], 2 * tokens * 1e9 / 8_000_000)
            self.assertEqual(row['candidate_' + phase + '_tps'], 2 * tokens * 1e9 / 5_000_000)
            self.assertAlmostEqual(row[phase + '_delta_pct'], 60)
            self.assertAlmostEqual(row[phase + '_pair_a_delta_pct'], 100)
            self.assertAlmostEqual(row[phase + '_pair_b_delta_pct'], 50)
            self.assertEqual(out['totals'][phase]['control_ns'], 16_000_000)
            self.assertEqual(out['totals'][phase]['candidate_ns'], 10_000_000)
        self.assertEqual(row['control-a_checkpoint_capture_ns'], 99_000_000_000)
        self.assertNotIn('native_output_ids', row)

    def test_partial_or_reordered_runs_and_wrong_phase_flags_refuse(self):
        for mode in ('missing_run', 'missing_frontier', 'wrong_order', 'warmup_measured', 'int_flag', 'wrong_candidate'):
            runs = sample()
            if mode == 'missing_run':
                runs.pop()
            elif mode == 'missing_frontier':
                runs[3]['points'].pop()
            elif mode == 'wrong_order':
                runs[3], runs[4] = runs[4], runs[3]
            elif mode == 'warmup_measured':
                runs[0]['performance_assessed'] = True
            elif mode == 'int_flag':
                runs[2]['performance_assessed'] = 1
            else:
                runs[3]['candidate'] = False
            with self.subTest(mode=mode), self.assertRaises(AssertionError):
                subject.summarize(runs, [2048, 4096])

    def test_wrong_ns_and_checkpoint_counters_refuse(self):
        for field in ('prefill_ns', 'decode_ns'):
            for bad in (0, -1, True, float('nan'), 1.5):
                runs = sample()
                runs[3]['points'][0][field] = bad
                with self.subTest(field=field, value=bad), self.assertRaises(AssertionError):
                    subject.summarize(runs, [2048, 4096])
        runs = sample()
        runs[2]['points'][0]['checkpoint_restore_ns'] = True
        with self.assertRaises(AssertionError):
            subject.summarize(runs, [2048, 4096])

    def test_saved_rate_disagreement_cannot_publish(self):
        out = subject.summarize(old_review['runs'], p['depths'])
        saved = copy.deepcopy(old_review['points'])
        saved[1]['candidate']['AR'] *= 2
        with self.assertRaises(AssertionError):
            subject.compare_saved_points(out, saved)

    def test_missing_actual_collection_returns_wait_before_hash_or_publication(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(subject, 'H', Path(temporary)), patch.object(subject, 'sha') as digest, \
                    patch('sys.stdout', new_callable=io.StringIO) as output:
                self.assertEqual(subject.main(), 75)
            digest.assert_not_called()
            self.assertEqual(json.loads(output.getvalue())['state'], 'WAITING_FOR_ACTUAL_COMPLETE_COLLECTION')
            self.assertEqual(list(Path(temporary).iterdir()), [])


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Publication))
    if result.wasSuccessful():
        record = dict(passed=True, CPU_only=True, actual_CPU_unittest_cases=result.testsRun,
            private_R870_saved_frontiers_replayed=768, private_R870_measured_cells_replayed=128,
            original_private_review_sha256=subject.sha(root / 'independent-review.json'),
            current_R888_result=False, new_GPU_work=False, source_sha256={n: subject.sha(H / n)
                for n in ('publish-comparison.py', 'test-publication.py')}, future_grant=False)
        with (H / 'publication-method-checks.json').open('x') as target:
            json.dump(record, target, indent=2)
            target.write('\n')
        print(json.dumps(record))
    raise SystemExit(0 if result.wasSuccessful() else 1)
