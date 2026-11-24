# SPDX-License-Identifier: MIT
"""Correlate saved C17 PLE waits with ROCm API ancestry and actual async copies.

This reads diagnostic evidence only. No model/GPU operation or throughput claim.
Memory-copy correlation IDs name HSA calls, not necessarily the ancestor HIP call.
"""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def interval(row):
    a, b = int(row['Start_Timestamp']), int(row['End_Timestamp'])
    assert 0 < a <= b
    return a, b


def clipped(a, b, lo, hi):
    assert a <= b and lo <= hi
    return max(0, min(b, hi) - max(a, lo))


def ancestry(copy, hip_id, hip, hsa):
    """Follow SDK internal/ancestor IDs; missing, cyclic or unrelated roots fail."""
    n = copy['correlation_id']['internal']
    assert n > 0 and hip_id in hip
    seen = set()
    chain = []
    while n != hip_id:
        assert n not in seen and len(seen) < 64 and n in hsa
        seen.add(n)
        row = hsa[n]
        assert row['thread_id'] == hip[hip_id]['thread_id']
        chain.append(n)
        n = row['correlation_id']['ancestor']
    assert chain, 'The selected copy must have an actual HSA ancestor record'
    return chain


def check_event(wait, upload, marker, hip_csv, hip_json, copy_csv, copy_json, previous, narrow):
    a, b = interval(marker)
    hs, he = interval(hip_csv)
    cs, ce = interval(copy_csv)
    ps, pe = interval(previous)
    ns, ne = interval(narrow)
    assert marker['Function'] == 'LIE_PLE_UPLOAD:' + str(wait['id'])
    assert a <= upload['begin_ns'] <= hs <= he <= upload['end_ns'] <= b
    assert marker['Thread_Id'] == hip_csv['Thread_Id'] == str(hip_json['thread_id'])
    assert hip_csv['Function'] == 'hipMemcpyAsync'
    assert hip_json['start_timestamp'] == hs and hip_json['end_timestamp'] == he
    assert hip_json['correlation_id']['internal'] == int(hip_csv['Correlation_Id'])
    args = {v['name']: v['value'] for v in hip_json['args']}
    assert int(args['dst'], 0) == upload['dst'] and int(args['src'], 0) == upload['src']
    assert int(args['sizeBytes'], 0) == upload['bytes'] == wait['elements'] * 4
    assert int(args['stream'], 0) == upload['stream']
    assert hip_json['retval']['uint64_t_retval'] == 0
    assert copy_csv['Kind'] == 'MEMORY_COPY' and copy_csv['Direction'] == 'MEMORY_COPY_HOST_TO_DEVICE'
    assert copy_json['correlation_id']['internal'] == int(copy_csv['Correlation_Id'])
    assert copy_json['start_timestamp'] == cs and copy_json['end_timestamp'] == ce
    assert copy_json['bytes'] == upload['bytes']
    assert str(copy_json['stream_id']['handle']) == copy_csv['Stream_Id'] == narrow['Stream_Id']
    assert previous['Queue_Id'] == narrow['Queue_Id']
    assert previous['Stream_Id'] == narrow['Stream_Id']
    assert '::HcCombineVec4Kernel<float>' in previous['Kernel_Name']
    assert '::NarrowKernel<__half>' in narrow['Kernel_Name']
    assert wait['ready_ns'] <= wait['end_ns'] <= upload['begin_ns']
    assert hs <= cs < ce <= ns < ne and ps < pe <= ns
    # These are intersections of measured intervals, not subtracted throughput.
    gap = ns - pe
    copy_in_gap = clipped(cs, ce, pe, ns)
    wait_in_gap = clipped(wait['begin_ns'], wait['end_ns'], pe, ns)
    enqueue_in_gap = clipped(hs, he, pe, ns)
    residual = gap - copy_in_gap
    assert gap > 0 and residual >= 0 and copy_in_gap + residual == gap
    return dict(read_id=wait['id'], rows=wait['rows'], bytes=upload['bytes'],
        reader_active_ns=wait['ready_ns']-wait['submitted_ns'],
        owner_wait_wall_ns=wait['end_ns']-wait['begin_ns'],
        owner_wait_CPU_ns=wait['cpu_end_ns']-wait['cpu_begin_ns'],
        read_ready_before_owner_ns=max(0, wait['begin_ns']-wait['ready_ns']),
        owner_wait_in_gap_ns=wait_in_gap, H2D_enqueue_in_gap_ns=enqueue_in_gap,
        owner_return_before_previous_GPU_end_ns=pe-wait['end_ns'],
        upload_API_ns=he-hs, upload_enqueue_to_copy_start_ns=cs-he,
        copy_ns=ce-cs, gap_ns=gap, copy_in_gap_ns=copy_in_gap,
        gap_outside_copy_ns=residual, signed_gap_closure_ns=gap-copy_in_gap-residual,
        HIP_correlation_id=int(hip_csv['Correlation_Id']),
        HSA_copy_correlation_id=int(copy_csv['Correlation_Id']),
        GPU_queue=narrow['Queue_Id'], SDK_stream=narrow['Stream_Id'])


def check(log, directory, expected_roots=4):
    directory = Path(directory)
    reader_path = Path(__file__).with_name('review-ple-wait-timing.py')
    spec = importlib.util.spec_from_file_location('C17_ple_reader', reader_path)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    host_proof = reader.check(log, expected_roots)
    waits, uploads = {}, {}
    for line in Path(log).read_text().splitlines():
        if line.startswith('LIE_PLE_WAIT '):
            v = json.loads(line.split(' ', 1)[1])
            if not v['parent']:
                waits[v['id']] = v
        elif line.startswith('LIE_PLE_UPLOAD '):
            v = json.loads(line.split(' ', 1)[1]); uploads[v['read_id']] = v
    paths = {}
    def csv_rows(suffix):
        values = list(directory.rglob('*_' + suffix + '.csv'))
        assert len(values) == 1, suffix
        paths[suffix] = values[0]
        with values[0].open() as stream:
            result = list(csv.DictReader(stream))
        assert result, suffix
        return result
    markers = csv_rows('marker_api_trace')
    hip_csv = csv_rows('hip_api_trace')
    copies = csv_rows('memory_copy_trace')
    kernels = csv_rows('kernel_trace')
    json_paths = list(directory.rglob('*_results.json'))
    assert len(json_paths) == 1
    raw = json.loads(json_paths[0].read_text())
    assert set(raw) == {'rocprofiler-sdk-tool'} and len(raw['rocprofiler-sdk-tool']) == 1
    data = raw['rocprofiler-sdk-tool'][0]
    records = data['buffer_records']
    def index(name):
        rows = records[name]
        result = {x['correlation_id']['internal']: x for x in rows}
        assert len(result) == len(rows) and result and all(n > 0 for n in result)
        return result
    hip, hsa = index('hip_api'), index('hsa_api')
    copy_rows = records['memory_copy']; assert copy_rows
    output = []
    for n, wait in sorted(waits.items()):
        upload = uploads[n]
        marks = [x for x in markers if x['Function'] == 'LIE_PLE_UPLOAD:' + str(n)]
        assert len(marks) == 1
        marker = marks[0]; lo, hi = interval(marker)
        calls = [x for x in hip_csv if x['Function'] == 'hipMemcpyAsync'
                 and x['Thread_Id'] == marker['Thread_Id'] and lo <= interval(x)[0] <= interval(x)[1] <= hi]
        assert len(calls) == 1
        call = calls[0]; cid = int(call['Correlation_Id']); assert cid in hip
        operation = data['strings']['buffer_records'][hip[cid]['kind']]['operations'][hip[cid]['operation']]
        assert operation == 'hipMemcpyAsync'
        matches = []
        for copy in copy_rows:
            # Cheap ancestor filter; full selected chain is independently checked below.
            i = copy['correlation_id']['internal']; seen = set()
            while i in hsa and i not in seen:
                seen.add(i); i = hsa[i]['correlation_id']['ancestor']
            if i == cid:
                matches.append(copy)
        assert len(matches) == 1
        copy = matches[0]; chain = ancestry(copy, cid, hip, hsa)
        observed = [x for x in copies if int(x['Correlation_Id']) == copy['correlation_id']['internal']
                    and interval(x) == (copy['start_timestamp'], copy['end_timestamp'])]
        assert len(observed) == 1
        stream = observed[0]['Stream_Id']
        following = [x for x in kernels if '::NarrowKernel<__half>' in x['Kernel_Name']
                     and x['Stream_Id'] == stream and interval(x)[0] >= upload['begin_ns']]
        assert following
        narrow = min(following, key=lambda x: interval(x)[0])
        before = [x for x in kernels if x['Queue_Id'] == narrow['Queue_Id']
                  and interval(x)[1] <= interval(narrow)[0]]
        assert before
        previous = max(before, key=lambda x: interval(x)[1])
        proof = check_event(wait, upload, marker, call, hip[cid], observed[0], copy, previous, narrow)
        proof['HSA_ancestor_chain'] = chain
        proof['context'] = 2048 * (len(output) + 1)
        output.append(proof)
    assert len(output) == expected_roots
    return dict(passed=True, records=output, host_records_verified=host_proof['passed'],
        API_HSA_copy_ancestry_verified=True, exact_bytes_pointers_streams_verified=True,
        scope='Observed CPU/read/enqueue/async-copy and adjacent GPU intervals; no unprofiled throughput or historical causal claim.',
        input_sha256={str(path): digest(path) for path in [Path(log), json_paths[0], *paths.values()]})
