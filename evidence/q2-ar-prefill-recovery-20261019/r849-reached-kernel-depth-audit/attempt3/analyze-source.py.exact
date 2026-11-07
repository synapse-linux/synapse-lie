# SPDX-License-Identifier: MIT
"""Join saved reached trace names to the exact retained compiled GPU catalog.

CPU-only: no remote commands, model reads, compilation or device runtime. A
linked image match is distinct from a runtime-loaded code-object identity.
Unresolved names retain their actual duration and are never counted as covered.
"""
from collections import Counter, defaultdict
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
E = HERE.parent
read = lambda path: json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select_unique(name, candidates):
    rows = candidates.get(name, [])
    if len(rows) != 1:
        raise ValueError('Missing or ambiguous compiled identity: ' + name)
    return rows[0]


def geometry_valid(geometries, maximum):
    if (type(maximum) is not int or maximum <= 0 or not geometries or
            any(len(g) != 8 or any(type(v) is not int or v <= 0 for v in g[1:])
                or g[1]*g[2]*g[3] > maximum for g in geometries)):
        raise ValueError('Invalid observed launch geometry')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    assert all(os.environ.get(k) == '-1' for k in
               ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    (out/'analyze-source.py.exact').write_bytes(Path(__file__).read_bytes())
    inputs = {}

    def pinned(path):
        inputs[str(path.relative_to(ROOT))] = sha(path)
        return read(path)

    stage_dir = E/'r844-current-stage-and-HC-reuse-audit'
    publication = pinned(stage_dir/'publication-verification.json')
    stage = pinned(stage_dir/'analysis.json')
    assert publication['passed'] and publication['all128_tables_reconciled']
    assert sha(stage_dir/'analysis.json') == publication['analysis_sha256']
    assert stage['passed'] and stage['unknown_names'] == stage['unknown_duration_ns'] == 0
    closed = E/'r842-indexer-word-model-route'
    plan = pinned(closed/'window-plan.json')
    verified = pinned(closed/'verification.json')
    r = closed/plan['label']
    assert verified['passed'] and verified['external_passed']
    for name, key in (('strong-closure.json','strong_sha256'), ('release.json','release_sha256')):
        pinned(r/name)
        assert sha(r/name) == verified[key]
    review = pinned(r/'independent-review.json')
    strong = read(r/'strong-closure.json')
    assert sha(r/'independent-review.json') == strong['artifact_hashes']['independent-review.json']
    controls = [review['case_results'][i]['trace'] for i in (0, 2)]
    assert all(q['passed'] and not q['candidate'] for q in controls)
    assert controls[0]['actual_decode_forwards'] == 4
    for relative, expected in stage['input_sha256'].items():
        path = ROOT/relative
        assert sha(path) == expected, relative
        inputs[relative] = expected

    workspace = E/'r840-indexer-word-model-build/lie-indexer-word-model-build-20261107-r840/workspace'
    build = pinned(workspace/'build/build-receipt.json')
    assert build['passed'] and build['actual_CTests'] == 30
    binary = workspace/build['binaries']['captured']['path']
    assert sha(binary) == build['binaries']['captured']['sha256'] == plan['staged_sha256']['fixture-model']
    inputs[str(binary.relative_to(ROOT))] = sha(binary)
    images = sorted((workspace/'build/images-captured').glob('co*.hsaco'))
    expected_images = Counter(build['binaries']['captured']['images']['sha256_counts'])
    assert len(images) == 40 and Counter(sha(p) for p in images) == expected_images
    sys.path.insert(0, str(ROOT/'tools/qualification'))
    from amdgpu_metadata import read_kernel_notes
    from amdgpu_function_isa import count_function, function_extent, kernel_descriptor
    for name in ('amdgpu_metadata.py','amdgpu_function_isa.py','hip_codeobjects.py'):
        inputs['tools/qualification/'+name] = sha(ROOT/'tools/qualification'/name)
    aliases = read(E/'r759-current-prefill-costs/analysis.json')['role_normalizations']
    helpers = load('closed_stage_helpers', E/'r606-selected-sustained-profile/stage-helpers.py')
    commands = []

    def command(argv, stem, stdin=None):
        child = subprocess.run(argv, input=stdin, capture_output=True, timeout=90)
        path = out/(stem+'.txt')
        path.write_bytes(child.stdout)
        err = out/(stem+'.stderr')
        err.write_bytes(child.stderr)
        item = dict(argv=argv, actual_exit_code=child.returncode,
                    stdout=str(path.name), stdout_sha256=sha(path),
                    stderr=str(err.name), stderr_sha256=sha(err))
        commands.append(item)
        (out/'commands.json').write_text(json.dumps(commands, indent=2)+'\n')
        assert child.returncode == 0, item
        return child.stdout.decode()

    catalog = defaultdict(list)
    for image in images:
        text = command(['/usr/bin/llvm-readelf','--notes',str(image)], image.stem+'-notes')
        names = re.findall(r'^    \.name:\s+(\S+)\s*$', text, re.M)
        if not names:
            raise ValueError('Image has no kernel metadata: '+str(image))
        demangled = command(['/usr/bin/c++filt'], image.stem+'-names',
                            ('\n'.join(names)+'\n').encode()).splitlines()
        assert len(names) == len(demangled)
        for symbol, name in zip(names, demangled):
            catalog[name].append(dict(image=image, symbol=symbol, notes=text))
        inputs[str(image.relative_to(ROOT))] = sha(image)

    pp = controls[1]['prefill']
    ar = controls[0]['decode']
    reached = sorted(set(pp['counts']) | set(ar['counts']))
    assert len(pp['counts']) == stage['actual_prefill_names'] == 57
    assert sum(pp['counts'].values()) == stage['actual_prefill_calls'] == 213756
    assert sum(pp['durations_ns'].values()) == pp['kernel_ns']
    assert sum(ar['durations_ns'].values()) == ar['kernel_ns']
    geometries = defaultdict(list)
    for q in (pp, ar):
        for g in q['geometry']:
            geometries[g[0]].append(g)
    # Explicit loaded-image records only cover the indexer diagnostic targets;
    # do not upgrade the other linked-object joins to loaded-module evidence.
    loaded = {v['sha256'] for index in (0, 2)
              for v in read(closed/'analysis.json')['cases'][index]['loaded_images'].values()}
    static, unresolved, first_control = [], [], None
    for i, name in enumerate(reached):
        family = helpers.family(aliases.get(name, name))
        costs = dict(PP_profile_ns=pp['durations_ns'].get(name, 0),
                     AR4_profile_ns=ar['durations_ns'].get(name, 0),
                     PP_calls=pp['counts'].get(name, 0), AR4_calls=ar['counts'].get(name, 0))
        try:
            row = select_unique(name, catalog)
        except ValueError as error:
            unresolved.append(dict(kernel=name, family=family, reason=str(error),
                                   compiled_matches=len(catalog.get(name, [])), **costs))
            continue
        image, symbol, text = row['image'], row['symbol'], row['notes']
        notes = read_kernel_notes(text, symbol)
        fields = notes['fields']
        geometry_valid(geometries[name], fields['.max_flat_workgroup_size'])
        start, size, _ = function_extent(image, symbol)
        asm = command(['/usr/bin/llvm-objdump','-d','--disassemble-symbols='+symbol,
                       '--start-address='+hex(start),'--stop-address='+hex(start+size),str(image)],
                      f'kernel-{i:03d}-function')
        body = count_function(image, symbol, asm)
        address, descriptor = kernel_descriptor(image, symbol)
        assert body['full_function_byte_coverage'] and fields['.wavefront_size'] in (32, 64)
        resources = {k: fields[k] for k in fields if k not in ('.name','.symbol')}
        match = dict(kernel=name, family=family, symbol=symbol,
                     image=str(image.relative_to(ROOT)), image_sha256=sha(image),
                     trace_name_observed=True, complete_image_linked_identity_verified=True,
                     runtime_loaded_image_identity_recorded=sha(image) in loaded,
                     resources=resources, observed_geometry=geometries[name],
                     descriptor_address=address, descriptor_hex=descriptor.hex(),
                     full_function=body, **costs)
        static.append(match)
        if first_control is None:
            first_control = (name, row, fields, asm)
    assert static and first_control
    negative = []

    def reject(name, call):
        try:
            call()
        except (AssertionError, ValueError, KeyError, TypeError):
            negative.append(name)
        else:
            raise AssertionError('Accepted malformed extraction: '+name)

    name, row, fields, asm = first_control
    reject('unmatched-name', lambda: select_unique(name+'incorrect', catalog))
    reject('ambiguous-name', lambda: select_unique(name, {name:[row,row]}))
    reject('wrong-target', lambda: read_kernel_notes(row['notes'].replace('gfx1151','gfx1201'), row['symbol']))
    reject('wrong-symbol', lambda: read_kernel_notes(row['notes'],row['symbol']+'incorrect'))
    reject('negative-resource', lambda: read_kernel_notes(re.sub(r'(?m)^(    \.vgpr_count:)[^\n]*$',r'\1 -1',row['notes']),row['symbol']))
    reject('oversized-workgroup', lambda: geometry_valid([[name,fields['.max_flat_workgroup_size']+1,1,1,1,1,1,1]],fields['.max_flat_workgroup_size']))
    reject('zero-grid', lambda: geometry_valid([[name,1,1,1,0,1,1,1]],fields['.max_flat_workgroup_size']))
    marker = re.search(r'//\s*[0-9A-Fa-f]+:\s*([0-9A-Fa-f]{8})',asm)
    assert marker
    changed = asm[:marker.start(1)]+f'{int(marker[1],16)^1:08X}'+asm[marker.end(1):]
    reject('changed-instruction-byte', lambda: count_function(row['image'],row['symbol'],changed))
    reject('missing-return-extent', lambda: count_function(row['image'],row['symbol'],asm[:marker.start()]))
    coverage = {}
    for phase, q, key in (('prefill',pp,'PP_profile_ns'),('AR4',ar,'AR4_profile_ns')):
        covered = sum(r[key] for r in static)
        missing = sum(r[key] for r in unresolved)
        assert covered+missing == q['kernel_ns']
        coverage[phase] = dict(total_ns=q['kernel_ns'], covered_ns=covered, unresolved_ns=missing,
                               covered_duration_percent=100*covered/q['kernel_ns'],
                               all_reached_names_bound=missing==0 and not any(q['counts'].get(r['kernel']) for r in unresolved))
    points = {p['context']:p for p in stage['points']}
    focus = []
    for n in (2048,8192,32768,65536,131072,262144):
        cell = points[n]
        for name, ns in sorted(cell['kernel_ns'].items(),key=lambda x:-x[1]):
            candidates = [r for r in static if r['kernel']==name]
            assert len(candidates) <= 1
            match = candidates[0] if candidates else None
            resource = match['resources'] if match else {}
            focus.append(dict(context=n,kernel=name,kernel_ms=ns/1e6,
                              kernel_share_percent=100*ns/cell['intervals']['kernel_ns'],
                              compiled_identity_matched=bool(match),
                              VGPR_used=resource.get('.vgpr_count'),
                              LDS_bytes=resource.get('.group_segment_fixed_size'),
                              scratch_bytes=resource.get('.private_segment_fixed_size')))
    def csv_out(name, rows):
        with (out/name).open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader(); writer.writerows(rows)
    csv_out('ranked-contexts.csv',focus)
    depth = dict(reached_trace_names=len(reached), compiled_unique_matches=len(static),
                 unresolved_names=len(unresolved), positive_scratch=sum(r['resources']['.private_segment_fixed_size']>0 for r in static),
                 spill_metadata_nonzero=sum(r['resources']['.sgpr_spill_count']>0 or r['resources']['.vgpr_spill_count']>0 for r in static),
                 used_VGPR_histogram=dict(Counter(r['resources']['.vgpr_count'] for r in static)),
                 wave_size_histogram=dict(Counter(r['resources']['.wavefront_size'] for r in static)),
                 static_LDS_histogram=dict(Counter(r['resources']['.group_segment_fixed_size'] for r in static)),
                 max_kernarg_bytes=max(r['resources']['.kernarg_segment_size']for r in static))
    result=dict(schema='lie.reached-kernel-depth-audit.v1',passed=True,CPU_only=True,
                source_sha256=sha(Path(__file__)),input_sha256=inputs,
                tool_sha256={n:sha(Path(n))for n in ('/usr/bin/llvm-readelf','/usr/bin/llvm-objdump','/usr/bin/c++filt')},
                actual_covered_full_functions=static, unresolved=unresolved, coverage=coverage,
                specialization_depth=depth, negative_controls=negative,
                own_catalog_complete=len(images)==40,
                entire_runtime_module_binding_complete=not unresolved and all(r['runtime_loaded_image_identity_recorded']for r in static),
                scratch_metadata_is_not_dynamic_spill_traffic=True,
                physical_bandwidth_or_occupancy_measured=False, fresh_throughput_measured=False,
                MTP_test_or_state_changed=False, model_or_kernel_source_changed=False,
                GPU_started=False, future_grant=False)
    (out/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items()if k not in ('actual_covered_full_functions','input_sha256','tool_sha256')}))


if __name__ == '__main__':
    main()
