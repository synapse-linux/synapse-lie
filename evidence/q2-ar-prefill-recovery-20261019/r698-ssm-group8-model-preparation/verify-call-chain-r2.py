# SPDX-License-Identifier: MIT
"""Verify the actual archived caller, C17 submit references and all client links."""
import hashlib
import json
import subprocess
from pathlib import Path
from elftools.elf.elffile import ELFFile

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


b = read(H / 'build-receipt.json')
assert b['passed'] and b['shared_C17_model_entry'] and b['shared_bench_server_captured_fatbin']
model = R / b['archives']['model']['path']
assert sha(model) == b['archives']['model']['sha256']
caller = subprocess.check_output(['ar', 'p', str(model), 'kernels.hip.cpp.o'])
normal = R / 'build/ssm-grid4-normal-r654/libgufo_qwen38_flash_next.a'
assert caller == subprocess.check_output(['ar', 'p', str(normal), 'kernels.hip.cpp.o'])
path = H / 'actual-unchanged-model-caller.o'
path.write_bytes(caller)
undefined = subprocess.check_output(['nm', '-u', str(path)], text=True)
assert ' U lie_hip_qwen_f16_ssm_variant\n' in undefined
submit = R / 'build/ssm-group8-model-r698/runtime' / b['actual_public_compile_commands']['submit']['output']
assert submit.exists()
needs = subprocess.check_output(['nm', '-u', str(submit)], text=True)
required = ['lie_qwen_ssm_grid4_fixed_plan', 'lie_hip_qwen_ssm_group8_resident',
            'lie_qualify_ssm_grid8', 'lie_hip_qwen_f16_ssm_variant_retained']
assert all(' U ' + name + '\n' in needs for name in required)
clients = {}
for role, pin in b['binaries'].items():
    binary = R / pin['path']
    assert sha(binary) == pin['sha256']
    with binary.open('rb') as stream:
        symbols = ELFFile(stream).get_section_by_name('.symtab')
        hits = [sym for sym in symbols.iter_symbols()
                if sym.name == 'lie_hip_qwen_f16_ssm_variant' and sym['st_shndx'] != 'SHN_UNDEF'
                and sym['st_info']['bind'] == 'STB_GLOBAL']
        assert len(hits) == 1 and hits[0]['st_info']['bind'] == 'STB_GLOBAL'
        assert hits[0]['st_info']['type'] == 'STT_FUNC'
        with submit.open('rb') as source_stream:
            own = ELFFile(source_stream).get_section_by_name('.symtab')
            original, = [x for x in own.iter_symbols() if x.name == 'lie_hip_qwen_f16_ssm_variant']
            assert hits[0]['st_size'] == original['st_size']
        localized = [x for x in symbols.iter_symbols() if x.name == 'lie_hip_qwen_f16_ssm_variant'
                     and x['st_info']['bind'] == 'STB_LOCAL']
        assert len(localized) == 1  # Unused original export in the saved qualifier.
        clients[role] = dict(binary_sha256=pin['sha256'], single_global_submit=True,
                             address=hits[0]['st_value'], bytes=hits[0]['st_size'], unused_qualified_local_export_count=len(localized))
    linkmap = (binary.parent / (role + '-link.map')).read_text()
    assert '(' + submit.name + ')' in linkmap
    assert 'lie_ssm_group8_host_handle' in linkmap
assert len(b['saved_HIP_handle_relocation_verified']) == 2
out = dict(passed=True, GPU_used=False, model_launch_verified=False,
    original_archived_model_caller_sha256=hashlib.sha256(caller).hexdigest(),
    original_model_caller_bytes_unchanged=True, actual_external_SSM_variant_reference=True,
    actual_C17_submit_sha256=sha(submit), required_submit_references=required,
    shared_C17_entry_in_all_three_clients=clients, exact_saved_HIP_handle_binding=True,
    no_numerical_rebuild=True, no_model_performance_claim=True)
(H / 'call-chain.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(dict(passed=True, actual_external_call=True, clients=list(clients), GPU_used=False)))
