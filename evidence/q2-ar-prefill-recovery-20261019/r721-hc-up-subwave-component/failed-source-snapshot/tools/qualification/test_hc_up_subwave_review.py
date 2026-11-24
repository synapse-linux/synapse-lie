# SPDX-License-Identifier: MIT
"""Exercise the complete saved-data reviewer using visibly synthetic CPU records.

These fixtures do not load GPU code, measure operators or qualify a model.
"""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import hc_up_subwave_arrays as reader
from test_hc_up_subwave_arrays import graph_events, write_synthetic_archive

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('hcu_complete_review', HERE / 'review-hc-up-subwave.py')
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


class CompleteReviewControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix='lie-hcu-review-cpu-')
        cls.root = Path(cls.temporary.name)
        audit_path = HERE.parents[1] / 'evidence/q2-ar-prefill-recovery-20261019/r717-hc-up-subwave-qualifier/binary-audit.json'
        audit = json.loads(audit_path.read_bytes())
        assert audit['passed'] and audit['actual_GPU_numerics'] is False
        cls.plan = dict(schema='synapse-lie.hc-up-subwave-component.v1', model_inference=False,
                        normal_default_changed=False, graph_symbols=audit['graph_symbols'],
                        loaded_images=audit['loaded_images'], CPU_test_records=True)
        cls.plan_bytes = (json.dumps(cls.plan, sort_keys=True) + '\n').encode()
        cls.want = hashlib.sha256(cls.plan_bytes).hexdigest()
        cls.status = dict(actual_exit_code=0, timed_out=False)
        cases = []
        for ident, spec in enumerate(reader.expected_headers()[:23]):
            _, _, pattern, origin, injected, witness = spec
            cases.append(dict(case=ident, pattern=pattern, origin=origin,
                              injected=bool(injected), witness=bool(witness),
                              changed_graph=ident >= 20, fp64_max_abs=0.0))
        graphs, old_names = graph_events()
        names = {old: new for before, after in zip(old_names, cls.plan['graph_symbols'], strict=True)
                 for old, new in zip(before, after, strict=True)}
        for event in graphs:
            if 'graph_node' in event:
                event['symbol'] = names[event['symbol']]
        timing = [dict(timing_round=i, warmup=i < 2, first=i % 2, calls=192,
                       conditioning_replays=128, native_ms=20 + i, candidate_ms=19 + i)
                  for i in range(14)]
        complete = dict(synthetic=True, model_inference=False, complete=True,
                        cases=23, records=263, graph_replays=3, timed_complete_arrays=1344,
                        refusals=54, one_bit_detector=True, closed=True, archive_closed=True)
        cls.events = cases + graphs + timing + [complete]
        assert len(cls.events) == 137
        report = dict(passed=True, memory_objects_observed=2, targets=[])
        for role, row in audit['complete_embedded_images'].items():
            image = Path(row['embedded_image_paths'][0]).read_bytes()
            assert hashlib.sha256(image).hexdigest() == cls.plan['loaded_images'][role]['sha256']
            (cls.root / ('expected-' + role + '.hsaco')).write_bytes(image)
            (cls.root / ('loaded-' + role + '-storage.hsaco')).write_bytes(image)
            report['targets'].append(dict(name=role, expected_prefix_bytes=len(image),
                                          loaded_storage_bytes=len(image)))
        (cls.root / 'loaded-codeobjects.json').write_text(json.dumps(report))
        write_synthetic_archive(cls.root / 'arrays.bin.gz')

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        (self.root / 'plan.json').write_bytes(self.plan_bytes)
        (self.root / 'fixture-exit.json').write_text(json.dumps(self.status))
        self.write_events(self.events)

    def write_events(self, events):
        (self.root / 'fixture.stdout.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in events))

    def rejected(self):
        with self.assertRaises((AssertionError, ValueError, KeyError, FileNotFoundError)):
            review.check(self.root, self.want)

    def test_complete_entrypoint_with_CPU_records(self):
        result = review.check(self.root, self.want)
        self.assertEqual(result['records'], 263)
        self.assertEqual(result['graph_contract'], dict(graphs=3, nodes=34, edges=31, explicit_arguments=238))
        self.assertEqual(result['timing']['measured_pairs'], 12)
        self.assertEqual(result['FP64_rows_by_destination'], [99840, 1480, 215040])
        self.assertFalse(result['model_performance_assessed'])
        self.assertFalse(result['quality_assessed'])
        # The checker evaluates synthetic saved records here. Its returned
        # launch flag is not published as evidence that any GPU code ran.

    def test_plan_hash_schema_and_scope(self):
        with self.assertRaises(AssertionError):
            review.check(self.root, '0' * 64)
        for key, value in [('schema', 'other'), ('model_inference', True),
                           ('normal_default_changed', True)]:
            with self.subTest(key=key):
                plan = copy.deepcopy(self.plan)
                plan[key] = value
                raw = json.dumps(plan).encode()
                (self.root / 'plan.json').write_bytes(raw)
                with self.assertRaises(AssertionError):
                    review.check(self.root, hashlib.sha256(raw).hexdigest())
        (self.root / 'plan.json').write_bytes(self.plan_bytes)

    def test_actual_exit_and_timeout(self):
        for status in [dict(actual_exit_code=1, timed_out=False),
                       dict(actual_exit_code=0, timed_out=True)]:
            with self.subTest(status=status):
                (self.root / 'fixture-exit.json').write_text(json.dumps(status))
                self.rejected()

    def test_event_envelope_and_complete_retirement(self):
        for kind in ['missing', 'duplicate', 'two-tags', 'closed', 'archive', 'detector', 'count']:
            events = copy.deepcopy(self.events)
            if kind == 'missing': events.pop(0)
            elif kind == 'duplicate': events.insert(0, events[0])
            elif kind == 'two-tags': events[0]['graph_node'] = 'unexpected'
            elif kind == 'closed': events[-1]['closed'] = False
            elif kind == 'archive': events[-1]['archive_closed'] = False
            elif kind == 'detector': events[-1]['one_bit_detector'] = False
            else: events[-1]['records'] -= 1
            with self.subTest(kind=kind):
                self.write_events(events)
                self.rejected()

    def test_case_metadata_and_optional_outputs(self):
        changes = [('case', 1), ('pattern', 99), ('origin', 3), ('injected', False),
                   ('witness', False), ('changed_graph', True), ('fp64_max_abs', -1),
                   ('fp64_max_abs', float('nan')), ('fp64_max_abs', True)]
        for key, value in changes:
            with self.subTest(key=key, value=value):
                events = copy.deepcopy(self.events)
                events[0][key] = value
                self.write_events(events)
                self.rejected()
        events = copy.deepcopy(self.events)
        events[0]['unexpected'] = True
        self.write_events(events)
        self.rejected()

    def test_late_graph_and_timing_checks_are_called(self):
        for kind in ['graph', 'timing']:
            with self.subTest(kind=kind):
                events = copy.deepcopy(self.events)
                if kind == 'graph':
                    next(row for row in events if 'graph_node' in row)['grid'][0] += 1
                else:
                    next(row for row in events if 'timing_round' in row)['calls'] = 1
                self.write_events(events)
                self.rejected()

    def test_late_full_module_comparison_is_called(self):
        path = self.root / 'loaded-candidate-storage.hsaco'
        original = path.read_bytes()
        try:
            path.write_bytes(original[:64] + bytes([original[64] ^ 1]) + original[65:])
            self.rejected()
        finally:
            path.write_bytes(original)


if __name__ == '__main__':
    unittest.main(verbosity=2)
