# SPDX-License-Identifier: MIT
"""Replay every saved machine function and price the reached specialization set."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def operator_name(name):
    result, depth = [], 0
    for c in name:
        if c == '<': depth += 1
        elif c == '>':
            depth -= 1
            assert depth >= 0
        elif depth == 0: result.append(c)
    assert depth == 0
    text = ''.join(result)
    balance = 0
    assert text.endswith(')')
    for i in range(len(text)-1, -1, -1):
        if text[i] == ')': balance += 1
        elif text[i] == '(':
            balance -= 1
            if balance == 0:
                return text[:i].removeprefix('void ').strip()
    raise ValueError('Invalid demangled function argument scope')


def main():
    out = H/'attempt3'
    assert not (H/'verification.json').exists(), 'Do not overwrite a review'
    assert sha(H/'analyze.py') == sha(out/'analyze-source.py.exact')
    a = read(out/'analysis.json')
    assert a['passed'] and a['CPU_only'] and not a['GPU_started']
    assert a['source_sha256'] == sha(H/'analyze.py')
    for relative, digest in a['input_sha256'].items(): assert sha(ROOT/relative) == digest, relative
    for name, digest in a['tool_sha256'].items(): assert sha(Path(name)) == digest, name
    commands = read(out/'commands.json')
    for c in commands:
        assert c['actual_exit_code'] == 0
        assert sha(out/c['stdout']) == c['stdout_sha256']
        assert sha(out/c['stderr']) == c['stderr_sha256']
    assert len(commands) == 151
    sys.path.insert(0,str(ROOT/'tools/qualification'))
    from amdgpu_metadata import read_kernel_notes
    from amdgpu_function_isa import count_function, kernel_descriptor
    reviewed, rows, explicit_params, kernargs = [], [], [], []
    for r in a['actual_covered_full_functions']:
        image = ROOT/r['image']
        assert sha(image) == r['image_sha256']
        notes = read_kernel_notes((out/(image.stem+'-notes.txt')).read_text(), r['symbol'])
        expected = {k:v for k,v in notes['fields'].items() if k not in ('.name','.symbol')}
        assert expected == r['resources']
        matched = [c for c in commands if '--disassemble-symbols='+r['symbol'] in c['argv']]
        assert len(matched) == 1
        c = matched[0]
        assert count_function(image, r['symbol'], (out/c['stdout']).read_text()) == r['full_function']
        address, descriptor = kernel_descriptor(image, r['symbol'])
        assert address == r['descriptor_address'] and descriptor.hex() == r['descriptor_hex']
        kinds = re.findall(r'^        \.value_kind:\s+(\S+)', notes['complete_selected_block'], re.M)
        assert kinds
        explicit = sum(not k.startswith('hidden_') for k in kinds)
        hidden = len(kinds)-explicit
        explicit_params.append(explicit); kernargs.append(expected['.kernarg_segment_size'])
        name = operator_name(r['kernel'])
        reviewed.append(dict(kernel=r['kernel'], operator=name,
                             explicit_metadata_arguments=explicit, hidden_metadata_arguments=hidden,
                             PP_ms_per_chunk_all128=r['PP_profile_ns']/128e6,
                             AR_ms_per_forward_4=r['AR4_profile_ns']/4e6))
        rows.append(dict(operator=name, kernel=r['kernel'],
                         PP_ms_per_chunk_all128=r['PP_profile_ns']/128e6,
                         AR_ms_per_forward_4=r['AR4_profile_ns']/4e6,
                         used_VGPR=expected['.vgpr_count'], LDS_bytes=expected['.group_segment_fixed_size'],
                         scratch_bytes=expected['.private_segment_fixed_size'],
                         kernarg_bytes=expected['.kernarg_segment_size'], explicit_arguments=explicit,
                         hidden_arguments=hidden, wave_size=expected['.wavefront_size'],
                         max_workgroup=expected['.max_flat_workgroup_size'],
                         function_bytes=r['full_function']['byte_size'],
                         static_instruction_packets=r['full_function']['instruction_packets'],
                         runtime_loaded_image_recorded=r['runtime_loaded_image_identity_recorded']))
    assert len(rows) == 71
    variants = Counter(r['operator'] for r in reviewed)
    def percentile(values, p):
        return sorted(values)[min(len(values)-1, (len(values)*p+99)//100-1)]
    profile = dict(reached_operator_bases=len(variants), reached_compiled_variants=len(rows),
                   variants_per_operator_median=statistics.median(variants.values()),
                   operators_with_one_reached_variant=sum(v==1 for v in variants.values()),
                   largest_reached_operator_variant_count=max(variants.values()),
                   explicit_arguments_median=statistics.median(explicit_params),
                   explicit_arguments_max=max(explicit_params),
                   kernarg_bytes_median=statistics.median(kernargs),
                   kernarg_bytes_p90=percentile(kernargs,90), kernarg_bytes_max=max(kernargs),
                   kernels_with_static_LDS=sum(r['LDS_bytes']>0 for r in rows),
                   kernels_with_nonzero_scratch=sum(r['scratch_bytes']>0 for r in rows),
                   wave_size_histogram=dict(Counter(r['wave_size']for r in rows)),
                   metadata_max_workgroup_histogram=dict(Counter(r['max_workgroup']for r in rows)),
                   scope='Only reached own compiled entries in two saved OFF profiles; not all compiled variants or physical occupancy')
    with (H/'reached-kernel-depth.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
    verification = dict(passed=True, CPU_only=True, source_sha256=sha(Path(__file__)),
                        analysis_sha256=sha(out/'analysis.json'), commands_sha256=sha(out/'commands.json'),
                        full_function_replay=71, metadata_and_descriptor_replay=71,
                        failed_attempts_retained=[dict(attempt=n,actual_exit_code=read(H/(n+'-thermal/result.json'))['exit_code'])for n in ('attempt1','attempt2')],
                        successful_attempt_exit=read(H/'attempt3-thermal/result.json')['exit_code'],
                        input_files_rehashed=len(a['input_sha256']), output_csv_sha256=sha(H/'reached-kernel-depth.csv'),
                        reached_depth=profile, coverage=a['coverage'], unresolved=a['unresolved'],
                        nine_deliberate_extraction_faults_rejected=len(a['negative_controls'])==9,
                        loaded_module_identity_not_inferred_for_unrecorded_entries=True,
                        physical_bandwidth_or_occupancy_claimed=False, performance_gain_claimed=False,
                        GPU_started=False, Mini_restarted=False, future_grant=False)
    (H/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    (H/'operator-variants.json').write_text(json.dumps(dict(variants),indent=2)+'\n')
    print(json.dumps(verification))


if __name__ == '__main__':
    main()
