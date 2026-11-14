#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Synthetic physical-boundary and final-I/O binding; no model or HTTP run."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools/qualification'))
import sampling_trace_reader as wire
import sampling_trace_witness as binding


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())
    path.chmod(0o600)


def fixture(root, source, name):
    case = root/name
    case.mkdir(mode=0o700)
    trace = case/'sampling.trace'
    shutil.copyfile(source, trace);trace.chmod(0o600)
    counts = wire.summary(trace)
    save(case/'server.log', (f"Sampling trace: events={sum(counts['events'].values())} "
         f"decisions={counts['decisions']} complete=yes final_io=ok\n").encode())
    save(case/'exit.json', {'schema': 'synapse-lie.sampling-capture-server-exit.v1',
         'actual_exit_code': 0, 'server_sha256': 'a'*64, 'trace_sha256': sha(trace)})
    prompt, output = [7]*19, [1, 1]
    save(case/'prompt.json', prompt)
    save(case/'output.json', output)
    save(case/'request.json', {'model': 'synthetic', 'messages': [{'role': 'user', 'content': 'PRIVATE-FIXTURE'}]})
    save(case/'witness.json', {'schema': 'synapse-lie.request-witness.v1', 'retired': True,
         'physical_ids_complete': True, 'job_id': 41, 'prompt_tokens': len(prompt),
         'output_tokens': len(output), 'output_token_limit': len(output),
         'reasoning_tokens': len(output), 'forced_reasoning_tokens': 0, 'finish': 2,
         'terminal_token': None})
    ref = lambda name: {'file': name, 'sha256': sha(case/name)}
    manifest = {'schema': 'synapse-lie.sampling-physical-binding.v1',
                'trace': ref('sampling.trace'), 'server_log': ref('server.log'), 'server_exit': ref('exit.json'),
                'jobs': [{key: ref(key+'.json') for key in ('witness', 'prompt', 'output', 'request')}]}
    path = case/'binding.json'
    save(path, manifest)
    return path


def update(path, key, transform):
    manifest = json.loads(path.read_bytes())
    ref = manifest[key] if key in ('trace', 'server_exit', 'server_log') else manifest['jobs'][0][key]
    source = path.parent/ref['file']
    value = transform(source.read_bytes())
    save(source, value)
    ref['sha256'] = sha(source)
    save(path, manifest)


def edit_json(fn):
    def transform(raw):
        value = json.loads(raw)
        fn(value)
        return value
    return transform


def stopped(raw):
    data = bytearray(raw)
    at = 48
    while at < len(data):
        size = struct.unpack_from('<Q', data, at+8)[0]
        body = bytearray(data[at+24:at+24+size])
        event = wire.decode(body)
        if event['kind'] == 4:
            identity = struct.unpack_from('<I', body, 28)[0]
            struct.pack_into('<I', body, 32+identity+8, 1)
            data[at+24:at+24+size] = body
            struct.pack_into('<Q', data, at+24+size, wire.fnv(body, wire.fnv(data[at:at+24])))
            return bytes(data)
        at += size+32
    raise AssertionError('end fixture missing')


def main():
    assert len(sys.argv) == 2
    factory = Path(sys.argv[1])
    with tempfile.TemporaryDirectory(prefix='lie-trace-witness-') as folder:
        root = Path(folder)
        generated = root/'generated';generated.mkdir(mode=0o700)
        subprocess.run([str(factory), str(generated)], check=True, capture_output=True)
        source = generated/'accepted/sampling.trace'
        path = fixture(root, source, 'length')
        before = {p.name: sha(p) for p in path.parent.iterdir()}
        result = binding.bind(path, 8)
        assert result['physical_output_coverage_complete']
        assert result['matched_output_tokens'] == result['physical_output_tokens'] == 2
        assert result['server_success_and_final_io_report_checked']
        assert not result['qualified_inference'] and not result['conditional_laws_checked']
        assert not result['HTTP_tokenization_checked'] and not result['stop_token_semantics_checked']
        assert not result['inventory_provenance_verified'] and not result['GPU_used']
        assert before == {p.name: sha(p) for p in path.parent.iterdir()}
        digest = hashlib.sha256()
        list(wire.frames(source, digest=digest))
        assert digest.hexdigest() == sha(source)
        # A STOP's selected terminal ID need not be in physical output IDs.
        natural = fixture(root, source, 'natural-stop')
        update(natural, 'trace', stopped)
        digest = sha(natural.parent/'sampling.trace')
        update(natural, 'server_exit', edit_json(lambda x: x.update(trace_sha256=digest)))
        update(natural, 'witness', edit_json(lambda x: x.update(finish=1, terminal_token=3)))
        assert binding.bind(natural, 8)['physical_output_coverage_complete']
        # Unknown terminal metadata can be a core string stop; it is incomplete.
        update(natural, 'witness', edit_json(lambda x: x.update(terminal_token=None)))
        assert not binding.bind(natural, 8)['physical_output_coverage_complete']
        negative = []
        def refuse(name, key, transform, category):
            path = fixture(root, source, name)
            update(path, key, transform)
            try:
                binding.bind(path, 8)
            except wire.InvalidTrace as error:
                assert str(error) == category, (name, str(error), category)
            else:
                raise AssertionError('invalid binding accepted: '+name)
            negative.append(category)
        refuse('output-different', 'output', edit_json(lambda x: x.__setitem__(1, 2)), 'physical_output_mismatch')
        refuse('unretired', 'witness', edit_json(lambda x: x.update(retired=False)), 'unretired_or_incomplete_witness')
        refuse('incomplete', 'witness', edit_json(lambda x: x.update(physical_ids_complete=False)), 'unretired_or_incomplete_witness')
        refuse('wrong-job', 'witness', edit_json(lambda x: x.update(job_id=42)), 'unbound_trace_job')
        refuse('boolean-count', 'witness', edit_json(lambda x: x.update(output_tokens=True)), 'invalid_witness_counts')
        refuse('false-count', 'witness', edit_json(lambda x: x.update(output_tokens=1)), 'witness_count_mismatch')
        refuse('cancelled', 'witness', edit_json(lambda x: x.update(finish=3)), 'unsupported_witness_finish')
        refuse('forced', 'witness', edit_json(lambda x: x.update(forced_reasoning_tokens=1)), 'witness_count_mismatch')
        refuse('length-terminal', 'witness', edit_json(lambda x: x.update(terminal_token=3)), 'length_witness_mismatch')
        refuse('natural-without-stop', 'witness', edit_json(lambda x: x.update(finish=1, terminal_token=3)), 'finish_outcome_mismatch')
        refuse('bad-id', 'output', edit_json(lambda x: x.__setitem__(1, 8)), 'invalid_physical_ids')
        refuse('bool-id', 'prompt', edit_json(lambda x: x.__setitem__(0, True)), 'invalid_physical_ids')
        refuse('short-prompt', 'prompt', edit_json(lambda x: x.pop()), 'witness_count_mismatch')
        refuse('no-request', 'request', lambda _: [], 'invalid_bound_request')
        refuse('bad-exit', 'server_exit', edit_json(lambda x: x.update(actual_exit_code=1)), 'invalid_server_exit_receipt')
        refuse('bool-exit', 'server_exit', edit_json(lambda x: x.update(actual_exit_code=False)), 'invalid_server_exit_receipt')
        refuse('wrong-trace-exit', 'server_exit', edit_json(lambda x: x.update(trace_sha256='b'*64)), 'invalid_server_exit_receipt')
        refuse('bad-final-io', 'server_log', lambda x: x.replace(b'final_io=ok', b'final_io=failed'), 'final_io_report_mismatch')
        refuse('double-final-io', 'server_log', lambda x: x+x, 'final_io_report_mismatch')
        refuse('no-final-io', 'server_log', lambda _: b'ordinary log\n', 'final_io_report_mismatch')
        refuse('wrong-final-count', 'server_log', lambda x: x.replace(b'events=5', b'events=6'), 'final_io_report_mismatch')
        path = fixture(root, source, 'wrong-hash')
        (path.parent/'output.json').write_bytes(b'[1,2]')
        try:
            binding.bind(path, 8)
        except wire.InvalidTrace as error:
            assert str(error) == 'binding_sha256_mismatch'
        else:
            raise AssertionError('different hash accepted')
        for name, leaf, category in [('nonprivate', 'output.json', 'private_binding_file_required'),
                                     ('hardlink', 'sampling.trace', 'private_file_required')]:
            path = fixture(root, source, name)
            if name == 'nonprivate':
                (path.parent/leaf).chmod(0o644)
            else:
                os.link(path.parent/leaf, path.parent/'extra-link')
            try:
                binding.bind(path, 8)
            except wire.InvalidTrace as error:
                assert str(error) == category
            else:
                raise AssertionError('nonprivate artifact accepted')
        for name, key, transform, category in [
                ('escape', 'server_log', {'file': '../log', 'sha256': 'a'*64}, 'invalid_binding_reference'),
                ('nul', 'server_log', {'file': 'bad\0log', 'sha256': 'a'*64}, 'invalid_binding_reference'),
                ('duplicate-file', 'server_log', None, 'duplicate_binding_file')]:
            path = fixture(root, source, name)
            value = json.loads(path.read_bytes())
            value[key] = transform if transform is not None else value['trace']
            save(path, value)
            try:
                binding.bind(path, 8)
            except wire.InvalidTrace as error:
                assert str(error) == category
            else:
                raise AssertionError('invalid path accepted')
        # CLI emits no private request content or filenames and preserves exits.
        command = [sys.executable, '-B', str(ROOT/'tools/qualification/sampling_trace_witness.py'),
                   str(root/'length/binding.json'), '--vocab', '8']
        for case, expected in [('length', 0), ('natural-stop', 2), ('output-different', 1)]:
            command[3] = str(root/case/'binding.json')
            q = subprocess.run(command, capture_output=True, timeout=10)
            assert q.returncode == expected, (case, q.stderr)
            assert b'PRIVATE-FIXTURE' not in q.stdout and b'output.json' not in q.stdout
            assert not json.loads(q.stdout)['qualified_inference']
    print('Physical IDs, retired witnesses and final-I/O binding: PASS (HOST-NOT-INFERENCE)')


if __name__ == '__main__':
    main()
