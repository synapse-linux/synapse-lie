# SPDX-License-Identifier: MIT
"""CPU retirement projection controls, never a collected native Mini result."""
import copy
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mini_thinking_retirement as retirement


def fixture():
    rows = [dict(task='CPU-fixture-' + str(index), passed=index not in (4, 9),
        exception_type='AgentTimeoutError' if index == 9 else None,
        task_wall_seconds=100.0 + index, native_receipt_sha256=f'{index:064x}',
        reasoning_tokens=1000 + index) for index in range(19)]
    table = [dict(task=row['task'], on_passed=row['passed'],
        on_exception_type=row['exception_type'], on_task_seconds=row['task_wall_seconds'],
        on_receipt_sha256=row['native_receipt_sha256'], on_reasoning_tokens=row['reasoning_tokens'])
        for row in rows]
    binding = dict(plan_sha256='a' * 64, strong_sha256='b' * 64,
                   release_sha256='c' * 64, summary_sha256='d' * 64)
    report = dict(schema='lie.original-mini-thinking-comparison.v1', original_tasks=19,
        off_process_scopes=2, on_process_scopes=1, original_first_timeout_preserved=True,
        on_source_receipts=binding, reporter_source_sha256=retirement.SOURCES['mini_thinking_comparison.py'],
        verifier_evidence=dict(classifier_source_sha256=retirement.SOURCES['mini_verifier_evidence.py']),
        quality_promoted=False, new_GPU_work=False, future_grant=False,
        raw_verdict_changes_are_mode_quality_gains=False,
        paired_repetitions_or_statistical_quality_gain=False, tasks=table, on_reward_one=17)
    return report, rows, binding


class RetirementMethods(unittest.TestCase):
    def test_failed_task_and_timeout_are_preserved_without_requiring_all_pass(self):
        report, rows, binding = fixture()
        retirement.check_report(report, rows, binding)
        self.assertFalse(report['tasks'][4]['on_passed'])
        self.assertEqual(report['tasks'][9]['on_exception_type'], 'AgentTimeoutError')

    def test_refuse_wrong_counts_scope_receipts_and_quality_promotion(self):
        report, rows, binding = fixture()
        for field, value in [('original_tasks', 18), ('original_tasks', True),
                             ('off_process_scopes', 1), ('on_process_scopes', True),
                             ('original_first_timeout_preserved', False),
                             ('reporter_source_sha256', '0' * 64), ('on_reward_one', 19),
                             ('on_reward_one', True), ('quality_promoted', True),
                             ('new_GPU_work', True), ('future_grant', True),
                             ('raw_verdict_changes_are_mode_quality_gains', True),
                             ('paired_repetitions_or_statistical_quality_gain', True)]:
            bad = copy.deepcopy(report);bad[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(AssertionError):
                retirement.check_report(bad, rows, binding)
        for field in binding:
            bad = copy.deepcopy(report);bad['on_source_receipts'][field] = '0' * 64
            with self.subTest(receipt=field), self.assertRaises(AssertionError):
                retirement.check_report(bad, rows, binding)

    def test_refuse_native_row_loss_or_rewritten_failure_time_and_reasoning(self):
        report, rows, binding = fixture()
        for field, value in [('task', 'another-CPU-fixture'), ('on_passed', True),
                             ('on_passed', 0), ('on_exception_type', 'RuntimeError'),
                             ('on_task_seconds', 1.0), ('on_receipt_sha256', 'f' * 64),
                             ('on_reasoning_tokens', 0)]:
            bad = copy.deepcopy(report);bad['tasks'][4][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(AssertionError):
                retirement.check_report(bad, rows, binding)
        bad = copy.deepcopy(report);bad['tasks'].pop()
        with self.assertRaises(AssertionError): retirement.check_report(bad, rows, binding)
        duplicate = copy.deepcopy(rows);duplicate[-1]['task'] = rows[0]['task']
        with self.assertRaises(AssertionError): retirement.check_report(report, duplicate, binding)

    def test_csv_must_be_exact_projection_of_published_json(self):
        report, _, _ = fixture()
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=list(report['tasks'][0]), lineterminator='\n')
        writer.writeheader();writer.writerows(report['tasks'])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'comparison.csv';path.write_bytes(output.getvalue().encode())
            retirement.check_csv(report, path)
            path.write_text(output.getvalue().replace('AgentTimeoutError', ''))
            with self.assertRaises(AssertionError): retirement.check_csv(report, path)

    def test_each_missing_final_file_refuses_before_loading_verifier(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory) / retirement.LABEL;home.mkdir()
            root = home / retirement.LABEL;root.mkdir()
            all_files = [home / name for name in retirement.LOCAL] + [root / name for name in retirement.TERMINAL]
            for path in all_files: path.write_text('{}')
            for path in all_files:
                path.unlink()
                with patch.object(retirement, 'load_verifier') as load:
                    with self.subTest(missing=str(path.relative_to(home))), self.assertRaises(retirement.NotReady):
                        retirement.bind_collected(home)
                    load.assert_not_called()
                path.write_text('{}')

    def test_modified_verifier_source_is_refused_before_import(self):
        with patch.object(retirement, 'sha', return_value='0' * 64), \
             patch.object(retirement.importlib, 'import_module') as load:
            with self.assertRaises(AssertionError): retirement.load_verifier()
            load.assert_not_called()


if __name__ == '__main__':
    unittest.main(verbosity=2)
