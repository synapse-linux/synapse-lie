# SPDX-License-Identifier: MIT
"""CPU-generated run records exercise the reviewer, never GPU qualification."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import struct
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m = load('lie_union_run_reviewer_test', HERE/'review-attention-mask-union-run.py')
oracle = load('lie_union_archive_test', HERE/'review-attention-mask-union.py')
rejects = []


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2)+'\n').encode()


def output_bytes(events):
    return b''.join((json.dumps(row)+'\n').encode() for row in events)


with tempfile.TemporaryDirectory(prefix='lie-union-run-CPU-only-') as temporary:
    root = Path(temporary)
    prior = ROOT/'evidence/q2-ar-prefill-recovery-20261019/r424-attention-union-oracle-preparation'
    receipt = json.loads((prior/'preparation.json').read_text())
    binary = ROOT/receipt['binary']['path']
    assert m.digest(binary) == receipt['binary']['sha256']
    image = prior/'compiled-images/co00.hsaco'
    assert m.digest(image) == receipt['image_sha256']
    for name, source in {
            'lie-attention-union-qualify': binary, 'expected-parent.hsaco': image,
            'review-attention-mask-union.py': HERE/'review-attention-mask-union.py',
            'review-attention-mask-union-run.py': HERE/'review-attention-mask-union-run.py'}.items():
        shutil.copyfile(source, root/name)
    specs = oracle.cases()
    # Full protocol inventory, all before/after masks and all seven counts.
    # Every byte here is generated on the CPU; no executable/device is run.
    with (root/'arrays.bin').open('wb') as archive:
        archive.write(oracle.MAGIC+struct.pack('<I', len(specs)))
        for s in specs:
            raw = oracle.input_bytes(s)
            truth = oracle.oracle(raw, s)
            groups = (s['rows']+3)//4
            archive.write(struct.pack('<8I', s['index'], s['rows'], s['start_pos'],
                                      s['mask_words'], groups, s['rows']*s['mask_words'], len(truth), 0))
            archive.write(raw)
            archive.write(raw)
            counts = struct.pack('<'+'I'*len(truth), *truth)
            archive.write(counts+counts+struct.pack('<2I', 0x5ca17eed, 0x5ca17eed))
        archive.write(oracle.TRAILER+struct.pack('<I', len(specs)))
    events = [dict(record=s['index'], rows=s['rows'], start=s['start_pos'],
                   mask_words=s['mask_words'], counts=((s['rows']+3)//4)*7,
                   immutable=True, guards=True) for s in specs]
    graph = dict(graph='changed-input', nodes=1, edges=0, symbol=m.SYMBOL,
                 grid=[3, 1, 1], block=[32, 1, 1], dynamic_lds=0,
                 mask=0x100000, output=0x200004, plan=[9, 32759, 2050, 3, 84])
    events.insert(32, graph)
    events.append(dict(complete=True, records=35, graph_replays=3, cleanup=True,
                       archive_closed=True, loaded_image=True,
                       model_inference=False, performance_assessed=False))
    plan = dict(schema=m.SCHEMA, cases=['fixture'], fixture_argv=m.ARGV,
                staged_sha256={n: m.digest(root/n) for n in m.REQUIRED_STAGE},
                loaded_images=dict(parent=dict(sha256=receipt['image_sha256'], bytes=image.stat().st_size)))
    image_report = dict(passed=True, memory_objects_observed=1,
                        targets=[dict(name='parent', expected_prefix_bytes=image.stat().st_size,
                                      loaded_storage_bytes=image.stat().st_size+8)])
    originals = {
        'plan.json': json_bytes(plan),
        'fixture-exit.json': json_bytes(dict(actual_exit_code=0, timed_out=False, argv=m.ARGV)),
        'fixture.stdout.jsonl': output_bytes(events), 'fixture.stderr.log': b'',
        'loaded-codeobjects.json': json_bytes(image_report),
        'loaded-parent-storage.hsaco': image.read_bytes()+b'padding!'}
    for name, raw in originals.items():
        (root/name).write_bytes(raw)
    expected = hashlib.sha256(originals['plan.json']).hexdigest()
    accepted = m.check(root, expected)
    assert accepted['passed'] and accepted['complete_array_records'] == 35
    assert accepted['graph']['captured_arguments'] == 3
    assert not accepted['model_overlap_assessed'] and not accepted['performance_assessed']

    def reject(label, filename, raw, resign=False):
        path = root/filename
        previous = path.read_bytes()
        path.write_bytes(raw)
        wanted = m.digest(root/'plan.json') if resign else expected
        try:
            m.check(root, wanted)
        except (AssertionError, ValueError, FileNotFoundError):
            rejects.append(label)
        else:
            raise AssertionError('Accepted '+label)
        finally:
            path.write_bytes(previous)

    for key, value in [('actual_exit_code', 1), ('actual_exit_code', True),
                       ('timed_out', True), ('argv', ['./wrong', '--qualify', '.'])]:
        row = dict(actual_exit_code=0, timed_out=False, argv=m.ARGV)
        row[key] = value
        reject('exit '+key+' '+str(value), 'fixture-exit.json', json_bytes(row))
    for key, value in [('schema', 'wrong'), ('cases', []), ('fixture_argv', ['./wrong'])]:
        row = copy.deepcopy(plan)
        row[key] = value
        reject('plan '+key, 'plan.json', json_bytes(row), True)
    reject('plan external hash', 'plan.json', originals['plan.json']+b' ')
    row = copy.deepcopy(plan)
    del row['staged_sha256']['lie-attention-union-qualify']
    reject('missing executable pin', 'plan.json', json_bytes(row), True)
    row = copy.deepcopy(plan)
    row['staged_sha256']['../escape'] = '0'*64
    reject('stage traversal', 'plan.json', json_bytes(row), True)
    for name in sorted(m.REQUIRED_STAGE):
        raw = (root/name).read_bytes()
        reject('changed stage '+name, name, raw+b' ')
    for key, value in [('nodes', 2), ('nodes', True), ('edges', 1), ('symbol', 'wrong'),
                       ('grid', [2, 1, 1]), ('block', [64, 1, 1]), ('block', [32, True, 1]),
                       ('dynamic_lds', 4), ('mask', 0), ('mask', True), ('mask', 2**64),
                       ('output', 0x100004), ('output', 0x200005),
                       ('plan', [9, 32759, 2050, 2, 84]), ('plan', [9, 32759, 2050, 3, 88])]:
        rows = copy.deepcopy(events)
        rows[32][key] = value
        reject('graph '+key+' '+str(value), 'fixture.stdout.jsonl', output_bytes(rows))
    for key in ['complete', 'cleanup', 'archive_closed', 'loaded_image']:
        rows = copy.deepcopy(events)
        rows[-1][key] = False
        reject('final '+key, 'fixture.stdout.jsonl', output_bytes(rows))
    for key, value in [('records', 34), ('graph_replays', 2),
                       ('model_inference', True), ('performance_assessed', True)]:
        rows = copy.deepcopy(events)
        rows[-1][key] = value
        reject('final '+key, 'fixture.stdout.jsonl', output_bytes(rows))
    for key, value in [('record', False), ('rows', 2), ('counts', 1),
                       ('immutable', False), ('guards', False)]:
        rows = copy.deepcopy(events)
        rows[0][key] = value
        reject('record '+key, 'fixture.stdout.jsonl', output_bytes(rows))
    rows = copy.deepcopy(events)
    rows[31], rows[32] = rows[32], rows[31]
    reject('graph event order', 'fixture.stdout.jsonl', output_bytes(rows))
    reject('missing event', 'fixture.stdout.jsonl', output_bytes(events[:-1]))
    reject('extra event', 'fixture.stdout.jsonl', output_bytes(events+events[-1:]))
    reject('truncated line', 'fixture.stdout.jsonl', originals['fixture.stdout.jsonl'][:-1])
    reject('JSON duplicate key', 'fixture.stdout.jsonl',
           originals['fixture.stdout.jsonl'].replace(b'"record": 0', b'"record": 0, "record": 0', 1))
    reject('stderr failure', 'fixture.stderr.log', b'Diagnostic resource closure: error\n')
    reject('loader reports failure', 'loaded-codeobjects.json',
           json_bytes(dict(image_report, passed=False)))
    reject('loader boolean count', 'loaded-codeobjects.json',
           json_bytes(dict(image_report, memory_objects_observed=True)))
    reject('no loaded target', 'loaded-codeobjects.json', json_bytes(dict(image_report, targets=[])))
    row = copy.deepcopy(image_report)
    row['targets'][0]['loaded_storage_bytes'] += 1
    reject('loaded storage size', 'loaded-codeobjects.json', json_bytes(row))
    row = copy.deepcopy(image_report)
    row['targets'][0]['name'] = 'candidate'
    reject('wrong loaded role', 'loaded-codeobjects.json', json_bytes(row))
    reject('loaded image bytes', 'loaded-parent-storage.hsaco', b'X'+originals['loaded-parent-storage.hsaco'][1:])
    row = copy.deepcopy(plan)
    row['loaded_images']['parent']['sha256'] = '0'*64
    reject('expected image pin', 'plan.json', json_bytes(row), True)
    row = copy.deepcopy(plan)
    row['loaded_images']['parent']['bytes'] += 1
    reject('expected image length', 'plan.json', json_bytes(row), True)
    # Reject incomplete archive and device data even when stdout claims success.
    path = root/'arrays.bin'
    size = path.stat().st_size
    with path.open('r+b') as stream:
        stream.seek(size-1)
        saved = stream.read(1)
        stream.truncate(size-1)
    try:
        m.check(root, expected)
    except (AssertionError, ValueError):
        rejects.append('incomplete full archive')
    else:
        raise AssertionError('Accepted incomplete archive')
    with path.open('ab') as stream:
        stream.write(saved)
    offset = 12+32+2*specs[0]['rows']*specs[0]['mask_words']*4
    with path.open('r+b') as stream:
        stream.seek(offset)
        saved = stream.read(4)
        stream.seek(offset)
        stream.write(struct.pack('<I', struct.unpack('<I', saved)[0]^1))
    try:
        m.check(root, expected)
    except (AssertionError, ValueError):
        rejects.append('device count disagrees with independent oracle')
    else:
        raise AssertionError('Accepted wrong device count')
    with path.open('r+b') as stream:
        stream.seek(offset)
        stream.write(saved)
    assert m.check(root, expected) == accepted
    archive_bytes = path.stat().st_size
    complete_counts = accepted['complete_counts_checked']

print(json.dumps(dict(passed=True, CPU_only=True, GPU_used=False,
                     synthetic_protocol_records=35, synthetic_graph_records=1,
                     full_archive_bytes=archive_bytes, complete_counts=complete_counts,
                     rejecting_controls=len(rejects), rejections=rejects,
                     actual_GPU_launch_proven=False, model_inference=False,
                     performance_assessed=False)))
