# SPDX-License-Identifier: MIT
"""R822 original walk reader, with positive prepared-phase duration validation.

Benchmark code,options and timing boundaries remain unchanged.

New-capacity output equivalence uses the first fully validated retained-normal
walk, not a golden stream from a different allocation. This is not task quality.
"""
import collections
import hashlib
import json
from pathlib import Path
import sys
import traceback

DEPTHS = list(range(2048, 8193, 2048))
CASES = ['control-warmup', 'candidate-warmup', 'control-a', 'candidate-a', 'candidate-b', 'control-b']
PERF = [c for c in CASES if not c.endswith('-warmup')]

def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def input_check(n,ids,tokens):
    assert ids['physical_ids']==tokens[:n]
    return hashlib.sha256(json.dumps(ids['physical_ids'],separators=(',',':')).encode()).hexdigest()
def job_check(n,j,pt,witness,last):
    assert j['prompt_tokens']==pt['prompt_tokens']==n
    assert j['prefill_tokens']==pt['prefill_tokens']==2048 and j['cached_tokens']==pt['cached_tokens']==n-2048
    assert j['output_tokens']==pt['output_tokens']==128 and (witness is None or j['output_ids']==witness) and j['finish']=='length'
    assert len(j['output_ids'])==128 and all(type(x)is int and 0<=x<248320 for x in j['output_ids'])
    assert j['prefill_calls']==1 and j['decode_calls']==128
    assert j['prefill_scope']=='prepared_phase_elapsed'and pt['prefill_scope']=='core_sync_elapsed'
    assert not any(j[k]for k in ['mtp_drafted_tokens','mtp_accepted_tokens','checkpoint_replayed_tokens','live_cached_tokens','ssd_cached_tokens'])
    assert not pt['replayed_tokens']and pt['restore_method']==('none'if n==2048 else'snapshot')
    assert j['checkpoint_prefill_ns']==pt['prefill_ns']and j['checkpoint_decode_ns']==pt['decode_ns']
    assert j['checkpoint_capture_ns']==pt['checkpoint_capture_ns']and j['checkpoint_restore_ns']==pt['checkpoint_restore_ns']
    assert j['checkpoint_payload_bytes']==pt['snapshot_payload_bytes']
    # The unchanged corpus walker deliberately omits an unused capture at its
    # final frontier; that frontier still restores the preceding exact prefix.
    if n==last:assert j['checkpoint_payload_bytes']==j['checkpoint_capture_ns']==0
    else:assert j['checkpoint_payload_bytes']>0 and j['checkpoint_capture_ns']>0
    for k in ['prefill_ns','decode_ns']:
        assert type(pt[k])is int and pt[k]>0
        assert type(j[k])is int and j[k]>0
    assert type(j['total_ns'])is int and j['total_ns']>=pt['prefill_ns']+pt['decode_ns']
    assert j['checkpoint_capture_ns']>=0 and j['checkpoint_restore_ns']>=0
    assert (j['checkpoint_restore_ns']==0)==(n==2048)

def geometry(p, case):
    q = dict(p); q['depths'] = DEPTHS
    q['expected_unique_rows'] = sum(p['expected_rows_by_point'])
    q['expected_identity'] = dict(p['expected_identity'], context_capacity=262273, ctx_max=8192, frontier_count=4)
    q['expected_event_counts'] = {k:4 if k in ['input','job','sample','walk_point'] else v for k,v in p['expected_event_counts'].items()}
    return q


def environment(case, p, r):
    stem = str(CASES.index(case)) + '-' + case
    return dict(p['fixed_environment'], LC_ALL='C', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
        LIE_QWEN_GDN_WINDOW8='0', LIE_BENCH_FORCE_SNAPSHOT='1',
        LIE_QWEN_PREFILL_SSM_SCHEDULE='0', LIE_QWEN_PREFILL_SSM_TILE128='0',
        LIE_DIAG_CODEOBJECT_DIRECTORY=str(r / (stem + '-images')))


def command(r, index, p):
    case = CASES[index]; q = geometry(p, case); stem = str(index) + '-' + case
    v = json.loads((r / (stem + '-command.json')).read_text()); a = v['argv']
    assert v['candidate'] == case.startswith('candidate') and v['same_binary'] is True and v['profiled'] is False
    assert v['predeclared_process_warmup'] == case.endswith('-warmup')
    assert v['performance_assessed'] == (case in PERF) and v['quality_assessed'] is False
    assert v['MTP_optimization_paused'] is True
    assert a[0] == str(r / ('qwen-candidate' if v['candidate'] else 'qwen-control'))
    flags = {'--model':p['model_path'], '--output':str(r / (stem + '.jsonl')),
        '--rope-scaling':'yarn2', '--prefill-chunk':'2048', '--users':'1', '--warmups':'0',
        '--kv-live-session-cache':'off', '--suite':'corpus-walk-core', '--tokens-file':str(r / 'tokens.json'),
        '--ctx-alloc':str(q['context']), '--ctx-start':'2048', '--ctx-max':str(q['depths'][-1]),
        '--step-incr':'2048', '--gen-tokens':'128', '--repetitions':'1', '--kv-cache-ram-mb':'0', '--restore':'auto'}
    assert len(a) == 2 * len(flags) + 2 and a.count('--ignore-eos') == 1 and '--mtp' not in a
    for key, value in flags.items():
        assert a.count(key) == 1 and a[a.index(key) + 1] == value, key
    assert v['env_delta'] == environment(case, p, r)
    assert 'LIE_QWEN_PLE_CONTEXT_RETENTION' not in v['env_delta']
    ex = json.loads((r / (stem + '-exit.json')).read_text())
    assert ex['actual_exit_code'] == ex['model_exit_code'] == 0
    assert ex['model_timed_out'] is False and ex['error'] is None
    return v


def walk(r, stem, q, witness):
    tokens = json.loads((r / 'tokens.json').read_text())
    inputs = []; jobs = []; points = []; samples = []; counts = collections.Counter(); identity = None; last = None
    for line in (r / (stem + '.jsonl')).open():
        row = json.loads(line); counts[row['event']] += 1; last = row
        if identity is None:
            assert row['event'] == 'identity'; identity = row; assert identity == q['expected_identity']
        if row['event'] == 'input':
            index = len(inputs); assert index < len(q['depths'])
            inputs.append(dict(physical_ids_sha256=input_check(q['depths'][index], row, tokens)))
        elif row['event'] == 'job': jobs.append(row)
        elif row['event'] == 'walk_point': points.append(row)
        elif row['event'] == 'sample': samples.append(row)
    assert last == dict(event='complete', exit_code=0)
    assert dict(counts) == q['expected_event_counts']
    assert len(inputs) == len(jobs) == len(points) == len(samples) == len(q['depths'])
    measurements = []
    for i, (n, j, pt, sample) in enumerate(zip(q['depths'], jobs, points, samples)):
        job_check(n, j, pt, None if witness is None else witness[i], q['depths'][-1])
        prep = sample['preparation']
        assert prep['available'] is True and prep['timing_valid'] is True
        assert all(prep[k] == 0 for k in ['tickets','io_outstanding','reader_output_bytes','io_failures'])
        assert all(type(prep[k]) is int and prep[k] >= 0 for k in ['reader_owned_bytes','read_calls','read_bytes','cache_hits'])
        assert prep['reader_owned_bytes'] == 5703936
        measurements.append(dict(context=n, prefill_ns=pt['prefill_ns'], decode_ns=pt['decode_ns'],
            pp_tps=2048e9/pt['prefill_ns'], tg_tps=128e9/pt['decode_ns'], total_ns=j['total_ns'],
            checkpoint_capture_ns=pt['checkpoint_capture_ns'], checkpoint_restore_ns=pt['checkpoint_restore_ns'],
            snapshot_payload_bytes=pt['snapshot_payload_bytes'], physical_input_sha256=inputs[i]['physical_ids_sha256'],
            native_output_ids=j['output_ids'], public_preparation=prep))
    return measurements


def check_case(r, index, p):
    case = CASES[index]; stem = str(index) + '-' + case; command(r, index, p); q = geometry(p, case)
    reference = r / 'reference-frontiers.json'
    reference_sha = sha(reference)
    assert reference_sha == p['staged_sha256']['reference-frontiers.json']
    saved = json.loads(reference.read_text())
    assert [x['context'] for x in saved['points']] == DEPTHS
    witness = [x['native_output_ids'] for x in saved['points']]
    measurements = walk(r, stem, q, witness)
    records=[]
    for line in (r/(stem+'.log')).open():
        if line.startswith('LIE_QWEN_ROW_STORAGE '):
            records.append({k:int(v) for k,v in (item.split('=') for item in line.split()[1:])})
        assert not line.startswith(('LIE_ROW_BACKING_CREATE ','LIE_ROW_BACKING_REJECT '))
    assert len(records)==1
    storage=records[0]
    assert set(storage)=={'status','selected','reused','bytes','copy_ns','verify_ns','scratch_bytes','reader_status','close_status'}
    assert storage['status']==2 and storage['reader_status']==storage['close_status']==0
    assert storage['selected']==0 and storage['bytes']==0
    assert storage['reused']==0
    assert storage['copy_ns']==storage['verify_ns']==storage['scratch_bytes']==0
    inspected=json.loads((r/(stem+'-storage.json')).read_text())
    assert inspected['passed'] and inspected['source_stat']==p['model_assets']['qwen']['stat']
    assert inspected['path']==p['model_path'] and inspected['unencoded_coverage_bytes']==102400491520
    assert inspected['source_offset']==44806635520 and inspected['source_bytes']==102400491520
    assert inspected==json.loads((r/'created-storage.json').read_text()), 'direct original storage metadata differs'
    policy=dict(automatic_storage_selected=False, direct_original_selected=True,records=records,normal_reader_unchanged=True,storage=inspected)
    images = r / (stem + '-images'); loaded = json.loads((images / 'loaded-codeobjects.json').read_text())
    assert loaded['passed'] is True and len(loaded['targets']) == 2
    expected = (r / 'expected-parent.hsaco').read_bytes()
    assert expected == (r / 'expected-candidate.hsaco').read_bytes()
    for role in ['parent','candidate']:
        assert (images / ('expected-' + role + '.hsaco')).read_bytes() == expected
        assert (images / ('loaded-' + role + '-storage.hsaco')).read_bytes() == expected
    return dict(case=case, points=measurements, policy=policy, loaded_images=loaded,
                validated_same_geometry_reference_sha256=reference_sha,
                all_physical_prefixes_and_native_output_vectors_checked=True,
                performance_assessed=case in PERF, predeclared_process_warmup=case.endswith('-warmup'))


def check(r, want):
    assert sha(r/'plan.json')==want
    p=json.loads((r/'plan.json').read_text())
    assert p['schema']=='synapse-lie.direct-original-AA8k.v1' and p['cases']==CASES
    for name,digest in p['staged_sha256'].items():assert sha(r/name)==digest,name
    binding=json.loads((r/'binding.json').read_text())
    assert binding['passed'] and binding['numerical_module_identical'] and binding['no_hot_observer'] and binding['no_GPU_preload']
    assert binding['automatic_storage_selection'] and not binding['diagnostic_wrapper']
    assert binding['binary_sha256']==p['staged_sha256']['qwen-control']==p['staged_sha256']['qwen-candidate']
    assert binding['hip_fatbin_sha256']==p['hip_fatbin_sha256']
    runs=[check_case(r,i,p) for i in range(len(CASES))]
    return dict(passed=True,runs=runs,actual_original_model_frontiers=4*len(CASES),
        same_geometry_output_equivalence=True,actual_backing_selection_verified=True,
        actual_loaded_native_images_verified=True,direct_original_reuse_verified=True,
        performance_assessed=True,quality_assessed=False,MTP_optimization_paused=True,
        normal_default_changed=False,ABBA_comparison=False)


if __name__ == '__main__':
    r = Path(sys.argv[1]); want = sys.argv[2]; out = dict(passed=False, plan_sha256=want)
    try: out.update(check(r, want))
    except Exception as error: out.update(error=repr(error), traceback=traceback.format_exc())
    (r / 'independent-review.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({k:v for k,v in out.items() if k not in ('runs','comparisons')}))
    raise SystemExit(0 if out['passed'] else 1)
