#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Fabricated timing/JSON fixtures only: no model, GPU, HTTP or performance run."""
import copy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

SOURCE = Path(__file__).resolve().parents[1] / 'tools/bench-report.py'
REPORT = runpy.run_path(str(SOURCE))


def fixture(users=1, emitted=3, stop=False):
    plan = dict(event='plan', schema='synapse-lie.cuda-bench.v1', engine='lie-owned-cuda',
                prompt_tokens=4, output_limit=3, context=64, chunk=4, concurrency=users,
                kv_bits=8, weights_bytes=100, loading_peak_device_bytes=100, loading_staging_bytes=20,
                session_device_bytes=30, session_pinned_bytes=10, session_host_bytes=10,
                accounted_bytes=1000, memory_budget_bytes=1024, metadata_only=False)
    timing = dict(event='run', status=0, mode='ar', seed=2**64-1, temperature=0, top_k=20,
                  top_p=.95, ignore_eos=False, load_ns=5_000_000_000, setup_ns=500_000_000,
                  generation_ns=4_000_000_000)
    requests = []
    for i in range(users):
        windows = emitted if stop else emitted - 1
        times = [1_000_000_000 * (n + 1) + i * 100_000_000 for n in range(emitted)]
        requests.append(dict(event='request', request=i, prompt_tokens=4, outputs=emitted,
                             position=4 + windows, finish=1 if stop else 2, outcome=0,
                             decode_windows=windows, prefill_to_sample_ns=1_000_000_000,
                             ttft_ns=times[0] if times else 0, last_output_ns=times[-1] if times else 0,
                             end_ns=3_500_000_000, ids=list(range(emitted)), token_ns=times))
    return [plan, dict(event='input', ids=[1, 2, 3, 4]), timing, *requests, dict(event='complete', exit_code=0)]


def resident_fixture(users=1, warmups=1, repetitions=3, emitted=3, stop=False):
    base = fixture(users, emitted, stop)
    base[0].update(schema='synapse-lie.cuda-bench.v2', warmups=warmups, repetitions=repetitions,
                   state_policy='fresh-session-per-trial')
    loaded = dict(event='loaded', status=0, load_ns=base[2].pop('load_ns'), shared_setup_ns=1000)
    base[2].update(prefill_logits='last', retirement_ns=100)
    rows = base[:2] + [loaded]
    for trial in range(warmups + repetitions):
        timing = copy.deepcopy(base[2]); requests = copy.deepcopy(base[3:-1])
        if trial == 0 and warmups:
            # A deliberately faster warmup must never bias measured medians.
            for row in requests:
                for k in ('prefill_to_sample_ns', 'ttft_ns', 'last_output_ns', 'end_ns'):
                    row[k] //= 2
                row['token_ns'] = [n // 2 for n in row['token_ns']]
        rows += [dict(event='trial', trial=trial, warmup=trial < warmups), timing, *requests,
                 dict(event='trial_complete', trial=trial, exit_code=0)]
    elapsed = loaded['load_ns'] + loaded['shared_setup_ns'] + (warmups+repetitions)*sum(base[2][k] for k in ('setup_ns', 'generation_ns', 'retirement_ns'))
    rows += [dict(event='complete', exit_code=0, trials=warmups+repetitions, campaign_ns=elapsed+1000)]
    return rows


def serial_fixture(mtp=True, first_only=False):
    """Fabricated protocol only; MTP can commit an unreturned output suffix."""
    rows = fixture()
    plan, timing, row = rows[0], rows[2], rows[3]
    limit = 1 if first_only else 5 if mtp else 3
    plan.update(gdn_flow='serial', serial_engine=True, runtime_sdk_bytes_unknown=True,
                physical_vocabulary=32, serial_client_metadata_bytes=40, mtp_depth=2,
                output_limit=limit, context_window=61, graphs=True, prefix_cache='fresh',
                logprobs=False, logprob_top=0, prefill_schedule='original-serial',
                sampling_position='absolute-state-position', prefetch_schedule='original-selected-prompt')
    timing.update(mode='mtp' if mtp else 'ar', gdn_flow='serial', graphs=True,
                  prefix_cache='fresh', sampling_backend='device', prefill_logits='last',
                  prefill_schedule='original-serial', sampling_position='absolute-state-position',
                  prefetch_schedule='original-selected-prompt', retirement_ns=100)
    committed = 0 if first_only else 6 if mtp else 2
    times = [1_000_000_000] if first_only else [1_000_000_000, 2_000_000_000, 2_000_000_000, 2_000_000_000, 3_000_000_000] if mtp else [1_000_000_000, 2_000_000_000, 3_000_000_000]
    row.update(outputs=limit, position=4+committed, decode_windows=0 if first_only else 2,
               cached_tokens=0, has_decode=not first_only, request_drafts=mtp,
               committed_count=committed, internal_token_count=committed+1,
               source_pending=mtp and not first_only, drafted=4 if mtp and not first_only else 0,
               accepted=4 if mtp and not first_only else 0, ids=list(range(limit)), token_ns=times,
               committed_ids=list(range(committed)), widths=[] if first_only else [3, 3] if mtp else [1, 1],
               keeps=[3, 3] if mtp and not first_only else [], probabilities=[],
               prefill_s_raw=.8, decode_s_raw=0 if first_only else 2.,
               prefill_window_ns=800_000_000, decode_window_ns=0 if first_only else 2_000_000_000,
               ttft_ns=times[0], last_output_ns=times[-1], original_stats=dict(prefill_s=.8, cached=0, drafts=mtp))
    if not first_only:
        row['original_stats'].update(decode_s=2., decode_tps=(limit-1)/2., rounds=2)
        if mtp: row['original_stats'].update(drafted=4, accepted=4, min_rows=3)
    return rows


class CudaReport(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='lie-cuda-report-')
        self.root = Path(self.temp.name)
        self.path = self.root / 'input.jsonl'

    def tearDown(self):
        self.temp.cleanup()

    def read(self, rows):
        self.path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        return REPORT['read_result'](self.path)

    def test_original_serial_mtp_commit_and_callback_scope(self):
        result = self.read(serial_fixture())
        row = result['runs'][0]['requests'][0]
        self.assertEqual(row['committed_count'], 6)
        self.assertEqual(row['outputs'], 5)
        self.assertEqual(row['internal_token_count'], 7)
        self.assertEqual(row['inter_token_ns'], [1_000_000_000, 0, 0, 1_000_000_000])
        self.assertEqual(row['prefill_original_tps'], 5)
        self.assertEqual(row['decode_original_tps'], 2)

    def test_original_serial_first_return_and_fresh_rate(self):
        row = self.read(serial_fixture(first_only=True))['runs'][0]['requests'][0]
        self.assertIsNone(row['decode_original_tps'])
        self.assertIsNone(row['inter_output_tps'])
        rows = serial_fixture(); rows[0]['prefix_cache'] = rows[2]['prefix_cache'] = 'reuse'
        rows[3]['cached_tokens'] = rows[3]['original_stats']['cached'] = 2
        row = self.read(rows)['runs'][0]['requests'][0]
        self.assertEqual(row['fresh_prefill_tokens'], 2)
        self.assertEqual(row['prefill_original_tps'], 2.5)
        self.assertEqual(row['prefill_to_sample_tps'], 2)

    def test_original_serial_rejects_drift_and_false_integer_aliases(self):
        cases = [(0, 'context_window', True), (0, 'physical_vocabulary', 4),
                 (0, 'logprobs', 1), (2, 'graphs', 1), (3, 'position', 9),
                 (3, 'accepted', 3), (3, 'keeps', [3, 2]),
                 (3, 'internal_token_count', 6), (3, 'committed_ids', [1, 1, 2, 3, 4, 5]),
                 (3, 'prefill_window_ns', 1), (3, 'widths', [4, 3])]
        for index, key, value in cases:
            with self.subTest(key=key):
                rows = serial_fixture(); rows[index][key] = value
                with self.assertRaises(ValueError): self.read(rows)
        rows = serial_fixture(); rows[3]['original_stats']['cached'] = False
        with self.assertRaises(ValueError): self.read(rows)
        rows = serial_fixture(mtp=False); rows[3]['token_ns'][2] = rows[3]['token_ns'][1]
        rows[3]['last_output_ns'] = rows[3]['token_ns'][-1]
        with self.assertRaises(ValueError): self.read(rows)

    def test_original_serial_probabilities_and_mixed_csv(self):
        rows = serial_fixture(); rows[0].update(logprobs=True, logprob_top=1)
        rows[3]['probabilities'] = [dict(position=4+i, id=i, logprob=-1., top=[[i, -1.]]) for i in range(5)]
        self.read(rows)
        rows[3]['probabilities'][1]['id'] = True
        with self.assertRaises(ValueError): self.read(rows)
        result = self.read(serial_fixture() + fixture())
        out = self.root/'serial-mixed-export'
        REPORT['export_cuda'](result, out, 'Fabricated serial/legacy wire only', plots=False)
        with (out/'summary.csv').open() as f: csv_rows = list(csv.DictReader(f))
        self.assertEqual(csv_rows[0]['committed_count'], '6')
        self.assertEqual(csv_rows[1]['committed_count'], 'unavailable')

    @unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'matplotlib is not installed')
    def test_original_serial_figures_preserve_raw_scope(self):
        result = self.read(serial_fixture())
        out = self.root/'serial-figures'
        REPORT['export_cuda'](result, out, 'Fabricated original serial wire only')
        self.assertTrue((out/'benchmark.png').stat().st_size)
        svg = (out/'benchmark.svg').read_text()
        self.assertIn('original prefill timer', svg)
        self.assertIn('original decode timer', svg)

    def test_original_serial_resident_policy_and_raw_distributions(self):
        base = serial_fixture(); plan = base[0]
        plan.update(schema='synapse-lie.cuda-bench.v2', warmups=1, repetitions=2,
                    state_policy='original-serial-engine')
        loaded = dict(event='loaded', status=0, load_ns=base[2].pop('load_ns'), shared_setup_ns=1000)
        rows = base[:2] + [loaded]
        for trial in range(3):
            rows += [dict(event='trial', trial=trial, warmup=trial==0),
                     copy.deepcopy(base[2]), copy.deepcopy(base[3]),
                     dict(event='trial_complete', trial=trial, exit_code=0)]
        elapsed = loaded['load_ns']+loaded['shared_setup_ns']+3*sum(base[2][k] for k in ('setup_ns','generation_ns','retirement_ns'))
        rows.append(dict(event='complete', exit_code=0, trials=3, campaign_ns=elapsed+1000))
        result = self.read(rows)
        groups = result['distributions']['requests'][0]
        self.assertEqual(groups['prefill_original_tps']['all'], [5., 5.])
        self.assertEqual(groups['decode_original_tps']['all'], [2., 2.])
        out = self.root/'serial-resident-export'
        REPORT['export_cuda'](result, out, 'Fabricated original serial resident wire only', plots=False)
        with (out/'distributions.csv').open() as f: exported = list(csv.DictReader(f))
        self.assertTrue(any(r['metric']=='decode_original_tps' and r['samples']=='2' for r in exported))
        rows[0]['state_policy']='reusable-slot-per-user'
        with self.assertRaises(ValueError): self.read(rows)

    def test_io_pool_accounting(self):
        rows = fixture(); rows[0].update(io_workers=16, io_worker_stack_bytes=16*524288,
                                        accounted_bytes=16*524288+1000, memory_budget_bytes=16*524288+1024)
        result = self.read(rows)
        self.assertEqual(result['runs'][0]['plan']['io_workers'], 16)
        out = self.root / 'io-export'
        REPORT['export_cuda'](result, out, 'Synthetic pool accounting', plots=False)
        with (out/'runs.csv').open() as f: exported = list(csv.DictReader(f))
        self.assertEqual(exported[0]['io_workers'], '16')
        self.assertEqual(exported[0]['io_worker_stack_bytes'], str(16*524288))
        for fields in [dict(io_workers=0), dict(io_workers=65), dict(io_workers=True),
                       dict(io_worker_stack_bytes=1), dict(accounted_bytes=1000)]:
            bad = copy.deepcopy(rows); bad[0].update(fields)
            with self.assertRaises(ValueError): self.read(bad)
        del rows[0]['io_workers']
        with self.assertRaises(ValueError): self.read(rows)

    def test_collective_memory_and_flow_identity(self):
        rows = fixture(2)
        rows[0].update(gdn_flow='collective', collective_slots=5, chunk=8,
                       collective_device_bytes=30, collective_pinned_bytes=10,
                       collective_metadata_bytes=10, accounted_bytes=190, memory_budget_bytes=200)
        rows[2]['gdn_flow'] = 'collective'
        result = self.read(rows)
        self.assertEqual(result['runs'][0]['plan']['accounted_bytes'], 190)
        bad = copy.deepcopy(rows); bad[0]['collective_device_bytes'] = 29
        with self.assertRaises(ValueError): self.read(bad)
        bad = copy.deepcopy(rows); bad[2]['gdn_flow'] = 'original-pending'
        with self.assertRaises(ValueError): self.read(bad)

    def test_collective_resident_observations_preserved(self):
        rows = resident_fixture(2)
        rows[0].update(gdn_flow='collective', collective_slots=5, state_policy='shared-original-slots',
                       collective_device_bytes=30, collective_pinned_bytes=10, collective_metadata_bytes=10)
        for row in rows:
            if row['event'] == 'run':
                row['gdn_flow'] = 'collective'
                row['admission'] = dict(policy='original-cache-policy', held_bytes=0, waits=0, ends=0)
        rows.insert(-1, dict(event='native_memory', failed=0, allocated_bytes=0))
        result = self.read(rows)
        self.assertEqual(result['observations'], [rows[-2]])
        self.assertIn('shared-original-slots', result['aggregation'])
        self.assertEqual(result['runs'][0]['timing']['admission']['policy'], 'original-cache-policy')
        rows[-2]['failed'] = 1
        with self.assertRaises(ValueError): self.read(rows)

    def test_prompt_schedule_and_decode_share_identity(self):
        rows = fixture()
        rows[0].update(prefill_schedule='original-priority', decode_share=0.5)
        rows[2].update(prefill_schedule='original-priority', decode_share=0.5)
        self.assertEqual(self.read(rows)['runs'][0]['timing']['decode_share'], 0.5)
        for values in [dict(prefill_schedule='client-order'), dict(decode_share=0),
                       dict(decode_share=-1), dict(decode_share=True), dict(decode_share=float('nan'))]:
            bad = copy.deepcopy(rows); bad[2].update(values)
            with self.assertRaises(ValueError): self.read(bad)
        bad = copy.deepcopy(rows); bad[0]['decode_share'] = -1
        with self.assertRaises(ValueError): self.read(bad)

    def test_absolute_sampling_position_identity(self):
        rows = fixture();rows[0]['sampling_position'] = rows[2]['sampling_position'] = 'absolute-state-position'
        self.assertEqual(self.read(rows)['runs'][0]['timing']['sampling_position'], 'absolute-state-position')
        rows[2]['sampling_position'] = 'output-ordinal'
        with self.assertRaises(ValueError): self.read(rows)

    def test_original_selected_read_ahead_identity(self):
        rows = fixture();rows[0]['prefetch_schedule'] = rows[2]['prefetch_schedule'] = 'original-selected-prompt'
        self.assertEqual(self.read(rows)['runs'][0]['timing']['prefetch_schedule'], 'original-selected-prompt')
        rows[2]['prefetch_schedule'] = 'all-filling-prompts'
        with self.assertRaises(ValueError): self.read(rows)

    def test_ple_storage_schedule_identity(self):
        for ssd in (False, True):
            rows = serial_fixture(mtp=False)
            rows[0].update(ple_storage='ssd' if ssd else 'mapped-ram', future_lookups_enabled=ssd)
            rows[0]['prefetch_schedule'] = rows[2]['prefetch_schedule'] = 'original-selected-prompt' if ssd else 'none'
            if ssd:
                rows.insert(-1, dict(event='ple_ssd_gather', mapped_virtual_bytes=0,
                                    algorithm='original-unique-component-runs-inverse',
                                    source_byte_scope='unique-rows-per-gather'))
            self.assertEqual(self.read(rows)['runs'][0]['plan']['ple_storage'], rows[0]['ple_storage'])
            rows[0]['future_lookups_enabled'] = not ssd
            with self.assertRaises(ValueError): self.read(rows)

    def test_bf16_ple_keeps_mapped_route_when_ssd_requested(self):
        rows = serial_fixture(mtp=False)
        rows[0].update(ple_storage='mapped-ram', ple_on_ssd_requested=True,
                       ple_bf16_tables=1, ple_ssd_tables=0, future_lookups_enabled=False)
        rows[0]['prefetch_schedule'] = rows[2]['prefetch_schedule'] = 'none'
        rows.insert(-1, dict(event='ple_mapped_gather', mapped_virtual_bytes=8192,
                            algorithm='original-per-shard-balanced',
                            source_byte_scope='copied-rows-including-duplicates'))
        plan = self.read(rows)['runs'][0]['plan']
        self.assertTrue(plan['ple_on_ssd_requested'])
        self.assertFalse(plan['future_lookups_enabled'])
        rows[0]['future_lookups_enabled'] = True
        with self.assertRaises(ValueError): self.read(rows)

    def test_mixed_ple_storage_has_per_table_accounting(self):
        rows = fixture()
        rows[0].update(ple_storage='mixed', future_lookups_enabled=True)
        rows[0]['prefetch_schedule'] = rows[2]['prefetch_schedule'] = 'original-selected-prompt'
        rows.insert(-1, dict(event='ple_mixed_gather', mapped_virtual_bytes=8192,
                            algorithm='original-per-table', source_byte_scope='per-table-format'))
        self.assertEqual(self.read(rows)['runs'][0]['plan']['ple_storage'], 'mixed')

    def test_exact_metrics_and_no_inferred_identity(self):
        r = self.read(fixture(2));run = r['runs'][0]
        self.assertIsNone(r['identity']['synthetic'])
        self.assertIsNone(r['identity']['warmups']);self.assertIsNone(r['identity']['repetitions'])
        self.assertEqual(run['physical_ids_sha256'], hashlib.sha256(b''.join(i.to_bytes(4, 'little') for i in [1, 2, 3, 4])).hexdigest())
        self.assertEqual(r['source_sha256'], hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertEqual(run['output_per_generation_wall_tps'], 1.5)  # 6 / 4s, not sum of per-request rates.
        self.assertEqual(run['requests'][0]['prefill_to_sample_tps'], 4)
        self.assertEqual(run['requests'][0]['inter_output_tps'], 1)  # 2 / 2s, first output excluded.
        self.assertEqual(run['requests'][0]['inter_token_ns'], [1_000_000_000, 1_000_000_000])
        self.assertEqual(run['requests'][1]['ttft_ns'], 1_100_000_000)
        self.assertEqual(run['timing']['seed'], 2**64-1)

    def test_resident_single_load_explicit_warmups_and_measured_distributions(self):
        data = self.read(resident_fixture(2))
        self.assertEqual(data['identity']['warmups'], 1)
        self.assertEqual(data['identity']['repetitions'], 3)
        self.assertEqual([r['trial'] for r in data['runs']], [0, 1, 2, 3])
        self.assertEqual([r['warmup'] for r in data['runs']], [True, False, False, False])
        self.assertEqual(data['campaign']['load_ns'], 5_000_000_000)
        self.assertEqual(data['input']['ids'], [1, 2, 3, 4])
        self.assertTrue(all('input' not in r for r in data['runs']))
        self.assertTrue(all('load_ns' not in r['timing'] for r in data['runs']))
        self.assertEqual(data['runs'][0]['requests'][0]['prefill_to_sample_tps'], 8)
        dist = data['distributions']['requests'][0]['prefill_to_sample_tps']
        self.assertEqual(dist, dict(median=4, min=4, max=4, all=[4, 4, 4]))
        self.assertEqual(data['distributions']['output_per_generation_wall_tps']['all'], [1.5]*3)
        out = self.root / 'resident'
        REPORT['export_cuda'](data, out, 'Fabricated resident trials', plots=False)
        with (out/'runs.csv').open() as f: runs = list(csv.DictReader(f))
        self.assertEqual([r['load_ns'] for r in runs], ['shared-campaign']*4)
        self.assertEqual([r['warmup'] for r in runs], ['True', 'False', 'False', 'False'])
        with (out/'campaign.csv').open() as f: campaign = list(csv.DictReader(f))
        self.assertEqual(len(campaign), 1);self.assertEqual(campaign[0]['load_ns'], '5000000000')
        with (out/'distributions.csv').open() as f: distributions = list(csv.DictReader(f))
        self.assertTrue(all(r['samples'] == '3' for r in distributions))

    def test_resident_failed_partial_duplicate_or_drifting_trials_refused(self):
        base = resident_fixture()
        cases = [base[:-1], base[:-2]+base[-1:], base+fixture(), base+base,
                 base[:3]+base[7:11]+base[3:7]+base[11:]]
        changes = [(0, 'warmups', True), (0, 'warmups', 128), (0, 'repetitions', 0),
                   (0, 'repetitions', 128), (0, 'state_policy', 'reuse'),
                   (2, 'status', 3), (2, 'load_ns', 0), (2, 'shared_setup_ns', 0),
                   (3, 'trial', 1), (3, 'warmup', 1), (3, 'warmup', False),
                   (4, 'status', 3), (4, 'load_ns', 1), (4, 'retirement_ns', 0),
                   (6, 'trial', 1), (6, 'exit_code', 3), (8, 'seed', 7),
                   (-1, 'exit_code', 3), (-1, 'trials', 3), (-1, 'campaign_ns', 1)]
        for index, key, value in changes:
            bad = copy.deepcopy(base); bad[index][key] = value; cases.append(bad)
        for rows in cases:
            with self.subTest(rows=rows):
                with self.assertRaises(ValueError): self.read(rows)

    def test_resident_no_warmup_and_nonemitting_stops(self):
        data = self.read(resident_fixture(warmups=0, repetitions=1, emitted=0, stop=True))
        self.assertIsNone(data['distributions']['requests'][0]['inter_output_tps'])
        self.assertIsNone(data['distributions']['requests'][0]['ttft_ns'])
        self.assertEqual(data['distributions']['requests'][0]['prefill_to_sample_tps']['all'], [4])
        self.assertEqual(len(self.read(resident_fixture(warmups=127, repetitions=1))['runs']), 128)

    def test_sampling_backend_validation_and_resident_drift(self):
        rows = resident_fixture()
        for row in rows:
            if row['event'] == 'run': row['sampling_backend'] = 'device'
        self.assertTrue(all(r['timing']['sampling_backend'] == 'device' for r in self.read(rows)['runs']))
        bad = copy.deepcopy(rows)
        next(row for row in bad if row['event'] == 'run')['sampling_backend'] = 'host'
        with self.assertRaises(ValueError): self.read(bad)
        for value in ('auto', None, 1, False):
            bad = fixture(); bad[2]['sampling_backend'] = value
            with self.subTest(value=value), self.assertRaises(ValueError): self.read(bad)

    def test_resident_cli_and_artifacts(self):
        self.read(resident_fixture()); out = self.root/'resident-cli'
        r = subprocess.run([sys.executable, '-B', str(SOURCE), str(self.path), '--output', str(out), '--no-plots'], capture_output=True, text=True, timeout=10)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)['artifacts'], ['summary.json','summary.csv','runs.csv','campaign.csv','distributions.csv'])

    def test_stop_zero_and_one_output_have_no_decode_rate(self):
        for n in (0, 1):
            r = self.read(fixture(emitted=n, stop=True))['runs'][0]['requests'][0]
            self.assertIsNone(r['inter_output_tps']);self.assertIsNone(r['inter_output_ns'])
            self.assertFalse(r['full_output_budget']);self.assertEqual(r['decode_windows'], n)
            self.assertEqual(r['position'], 4 + n)

    def test_concatenated_runs_kept_separate(self):
        rows = fixture() + fixture(2)
        r = self.read(rows)
        self.assertEqual([x['run'] for x in r['runs']], [0, 1])
        self.assertEqual([x['plan']['concurrency'] for x in r['runs']], [1, 2])
        self.assertEqual(len(r['runs'][0]['requests']), 1)
        self.assertEqual(len(r['runs'][1]['requests']), 2)

    def test_four_bit_cache_format_retained(self):
        for make in (fixture, resident_fixture):
            with self.subTest(schema=make.__name__):
                rows = make();rows[0]['kv_bits'] = 4
                r = self.read(rows)
                self.assertTrue(r['runs'])
                self.assertTrue(all(run['plan']['kv_bits'] == 4 for run in r['runs']))

    def test_failures_missing_reordered_or_duplicate_records_refused(self):
        base = fixture(2)
        cases = [base[:-1], base[:1], base[:-2] + base[-1:], base + base[:-1],
                 [base[0], base[2], base[1], *base[3:]], base[:-1] + [base[-2], base[-1]],
                 base[:-1] + [dict(event='complete', exit_code=1)],
                 base[:-1] + [dict(event='complete', exit_code=False)]]
        for rows in cases:
            with self.subTest(events=[x['event'] for x in rows]):
                with self.assertRaises(ValueError):self.read(rows)

    def test_corrupt_settings_counts_frontiers_and_times_refused(self):
        changes = [
            (0, 'metadata_only', True), (0, 'metadata_only', 0), (0, 'concurrency', True),
            (0, 'concurrency', 9), (0, 'prompt_tokens', 0), (0, 'output_limit', 4097),
            (0, 'context', 6), (0, 'chunk', 5), (0, 'kv_bits', 2),
            (0, 'memory_budget_bytes', 999), (0, 'accounted_bytes', 1),
            (1, 'ids', [True, 2, 3, 4]), (1, 'ids', [1, 2, 3]), (1, 'ids', [1, 2, 3, 2**31]),
            (2, 'status', 3), (2, 'status', False), (2, 'mode', 'mtp'), (2, 'ignore_eos', 0),
            (2, 'prefill_logits', 'invalid'), (2, 'seed', 2**64), (2, 'top_k', -1), (2, 'temperature', float('nan')),
            (2, 'top_p', float('inf')), (2, 'top_p', 1.1), (2, 'load_ns', 0),
            (2, 'generation_ns', 3_000_000_000),
            (3, 'request', 1), (3, 'prompt_tokens', 3), (3, 'outputs', 2),
            (3, 'outcome', 1), (3, 'finish', 3), (3, 'finish', 1), (3, 'position', 7),
            (3, 'decode_windows', 3), (3, 'ids', [0, -1, 2]),
            (3, 'prefill_to_sample_ns', 0), (3, 'prefill_to_sample_ns', 2_000_000_000),
            (3, 'ttft_ns', 999), (3, 'last_output_ns', 4_000_000_000),
            (3, 'end_ns', 2_000_000_000), (3, 'token_ns', [1_000_000_000, 1_000_000_000, 3_000_000_000]),
            (3, 'token_ns', [1_000_000_000, 3_000_000_000, 2_000_000_000]),
            (3, 'token_ns', [1_000_000_000, 2_000_000_000]), (3, 'token_ns', 'bad')]
        for index, key, value in changes:
            with self.subTest(index=index, key=key, value=value):
                rows = fixture();rows[index][key] = value
                with self.assertRaises(ValueError):self.read(rows)
        for key in ('ids', 'position', 'end_ns'):
            rows = fixture();del rows[3][key]
            with self.assertRaises(ValueError):self.read(rows)

    def test_nonemitting_eos_and_ignore_eos_consistency(self):
        rows = fixture(emitted=0, stop=True);rows[3]['ttft_ns'] = 1
        with self.assertRaises(ValueError):self.read(rows)
        rows = fixture(emitted=1, stop=True);rows[2]['ignore_eos'] = True
        with self.assertRaises(ValueError):self.read(rows)

    def test_duplicate_json_keys_and_numeric_limits(self):
        self.read(fixture())
        text = self.path.read_text().replace('"status": 0', '"status": 1, "status": 0')
        self.path.write_text(text)
        with self.assertRaisesRegex(ValueError, 'duplicate'):REPORT['read_result'](self.path)
        rows = fixture();rows[2]['temperature'] = 10**500
        with self.assertRaises(ValueError):self.read(rows)
        rows = fixture();rows[3]['end_ns'] = 2**64
        with self.assertRaises(ValueError):self.read(rows)
        with self.assertRaises(ValueError):self.read(fixture() * 129)

    def test_csv_preserves_every_request_and_raw_values(self):
        first = fixture();first[2]['prefill_logits'] = 'last';first[2]['sampling_backend'] = 'device'
        data = self.read(first + fixture(2));out = self.root / 'report with spaces'
        REPORT['export_cuda'](data, out, 'CPU fabricated metrics', plots=False)
        summary = json.loads((out / 'summary.json').read_text())
        self.assertEqual(summary['primary'], data);self.assertIsNone(summary['comparison'])
        with (out / 'summary.csv').open() as f:requests = list(csv.DictReader(f))
        with (out / 'runs.csv').open() as f:runs = list(csv.DictReader(f))
        self.assertEqual(len(requests), 3);self.assertEqual(len(runs), 2)
        self.assertEqual([r['run'] for r in requests], ['0', '1', '1'])
        self.assertEqual(json.loads(requests[0]['output_ids']), [0, 1, 2])
        self.assertEqual(float(requests[0]['inter_output_tps']), 1)
        self.assertEqual(int(requests[0]['prefill_to_sample_ns']), 1_000_000_000)
        self.assertEqual(int(runs[1]['generation_ns']), 4_000_000_000)
        self.assertEqual(runs[0]['seed'], str(2**64-1))
        self.assertEqual([r['prefill_logits'] for r in runs], ['last', 'unspecified'])
        self.assertEqual([r['sampling_backend'] for r in runs], ['device', 'host'])
        self.assertEqual([r['sampling_backend'] for r in requests], ['device', 'host', 'host'])
        self.assertTrue(all('Unclassified' in r['scope'] for r in requests + runs))
        before = (out / 'summary.json').read_bytes()
        with self.assertRaises(ValueError):REPORT['export_cuda'](data, out, 'overwrite', plots=False)
        self.assertEqual((out / 'summary.json').read_bytes(), before)

    def test_unqualified_comparison_rejected_before_export(self):
        data = self.read(fixture());out = self.root / 'not-created'
        for other in (data, {'identity': {'suite': 'core'}}):
            with self.assertRaises(ValueError):REPORT['compare'](data, other)
            with self.assertRaises(ValueError):REPORT['compare'](other, data)
        with self.assertRaises(ValueError):REPORT['export_cuda'](data, out, 'fixture', data, plots=False)
        self.assertFalse(out.exists())

    def test_cli_tables_need_no_matplotlib(self):
        self.read(fixture());out = self.root / 'cli csv'
        r = subprocess.run([sys.executable, '-B', str(SOURCE), str(self.path), '--output', str(out), '--no-plots'], capture_output=True, text=True, timeout=10)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)['artifacts'], ['summary.json', 'summary.csv', 'runs.csv'])
        self.assertFalse((out / 'benchmark.png').exists())

    def test_existing_simplified_schema_dispatch_and_comparison(self):
        packed = b''.join(i.to_bytes(4, 'little') for i in [1, 2, 3, 4])
        identity = dict(event='identity', schema='synapse-lie.bench.v1', suite='single',
                        synthetic=True, output_limit=2, warmups=0, repetitions=1)
        inp = dict(event='input', point=0, depth=0, users=1, context_capacity=64,
                   prompt_tokens=4, physical_ids=[1, 2, 3, 4], physical_ids_sha256=hashlib.sha256(packed).hexdigest())
        sample = dict(event='sample', point=0, rep=0, warmup=0, depth=0, users=1,
                      prompt_tokens=4, cache_tokens=0, prefill_tokens_per_user=4,
                      output_tokens=2, output_tokens_per_user=2, output_ids=[4, 5],
                      full_output_budget=1, stop=0, finite_frontiers=1, identical_input_peers_verified=1,
                      prefill_ns=100_000_000, decode_ns=200_000_000, prefill_tps=40, decode_tps=10,
                      prefill_logits_sha256='0'*64, decode_logits_sha256='1'*64)
        result = self.read([identity, inp, sample, dict(event='complete', exit_code=0)])
        self.assertEqual(result['identity']['suite'], 'single')
        self.assertEqual(result['configurations'][0]['prefill_tps']['all'], [40])
        self.assertTrue(REPORT['compare'](result, result)[0]['eligible'])

    def test_existing_core_and_state_schema_dispatch(self):
        packed = b''.join(i.to_bytes(4, 'little') for i in [1, 2, 3, 4])
        identity = dict(event='identity', schema='synapse-lie.core-bench.v1', suite='core',
                        execution='shared-reactive-core', users=1, synthetic=True,
                        output_limit=2, warmups=0, repetitions=1, context_capacity=64,
                        prefill_chunk=4, input_kind='physical-tokens')
        inp = dict(event='input', physical_ids=[1, 2, 3, 4], prompt_tokens=4,
                   physical_ids_sha256=hashlib.sha256(packed).hexdigest())
        sample = dict(event='sample', rep=0, users=1, warmup=0, wall_ns=1_000_000_000,
                      output_tokens=2, output_per_total_wall_tps=2,
                      decode_batches=0, decode_batch_rows=0, decode_single_calls=2)
        job = dict(event='job', rep=0, user=0, warmup=0, prompt_tokens=4, prefill_tokens=4,
                   output_tokens=2, output_bytes=2, prefill_ns=100_000_000, decode_ns=200_000_000,
                   prefill_calls=1, decode_calls=2, total_ns=400_000_000, output_ids=[4, 5],
                   finish='length', first_token_ns=200_000_000)
        result = self.read([identity, inp, sample, job, dict(event='complete', exit_code=0)])
        self.assertEqual(result['identity']['suite'], 'core')
        self.assertEqual(result['configurations'][0]['job_prefill_tps']['median'], 40)
        rows = [dict(event='identity', schema='synapse-lie.state-bench.v1', suite='state', state_abi=1),
                dict(event='input', checkpoint_tokens=4, prompt_tokens=4, context=64, chunk=4),
                dict(event='capture', retained_bytes=128, sections=1, capture_ns=1)]
        rows += [dict(event='pair', pair=i, exact_logits_and_tokens=1, reused_tokens=4, new_tokens=0,
                      decode_calls=2, output_ids=[4, 5], full_logits_sha256='0'*64,
                      fresh_prefill_ns=10, restore_ns=1, tail_prefill_ns=0) for i in range(3)]
        rows += [dict(event='complete', exit_code=0)]
        self.assertEqual(self.read(rows)['identity']['suite'], 'state')

    @unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'optional matplotlib unavailable')
    def test_actual_svg_and_png_and_dispatch(self):
        data = self.read(fixture() + fixture(2) + fixture(emitted=0, stop=True))
        out = self.root / 'scientific figures'
        REPORT['export'](data, out, 'CPU fabricated metrics — NOT INFERENCE')
        self.assertEqual((out / 'benchmark.png').read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
        svg = ET.parse(out / 'benchmark.svg').getroot()
        self.assertTrue(svg.tag.endswith('svg'))
        text = (out / 'benchmark.svg').read_text()
        for marker in ('NOT INFERENCE', 'Unclassified', 'Direct-client TTFT', 'Inter-output', 'includes prefill'):
            self.assertIn(marker, text)

    @unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'optional matplotlib unavailable')
    def test_resident_figures_preserve_trial_policy(self):
        data = self.read(resident_fixture());out = self.root/'resident-figures'
        REPORT['export_cuda'](data, out, 'FABRICATED RESIDENT DATA')
        text = (out/'benchmark.svg').read_text()
        self.assertIn('Explicit resident trials', text)
        self.assertIn('warmups retained', text)
        self.assertEqual((out/'benchmark.png').read_bytes()[:8], b'\x89PNG\r\n\x1a\n')


if __name__ == '__main__':
    unittest.main()
