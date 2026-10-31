# SPDX-License-Identifier: MIT
"""Independently enumerate PV reads and every compiled K packet assignment."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


build = read(H / 'layout-build.json')
assert build['passed'] and build['CPU_CTests'] == 2
assert all(x['actual_exit_code'] == 0 for x in build['commands'])
suite = ET.parse(H / 'ctest.xml').getroot()
assert suite.tag == 'testsuite' and suite.get('tests') == '2'
assert all(suite.get(key, '0') == '0' for key in ('failures', 'errors', 'disabled', 'skipped'))
cases = suite.findall('testcase')
assert {case.get('name') for case in cases} == {'attention_k_layout', 'attention_k_layout_sanitized'}
assert len(cases) == 2
for case in cases:
    assert case.get('status') == 'run'
    assert all(case.find(key) is None for key in ('failure', 'error', 'skipped'))
    payload = json.loads(case.find('system-out').text)
    assert payload['passed'] and payload['integer_layout_only'] and payload['checks'] > 2000000
for name, wanted in build['source_sha256'].items():
    assert sha(R / name) == wanted, name
for data in build['binaries'].values():
    assert sha(R / data['path']) == data['sha256']
B = R / 'build/attention-k-wave-layout-r637'
for filename in ('flags.make', 'link.txt'):
    assert '-fsanitize=address,undefined' in (B / 'CMakeFiles/attention_k_layout_sanitized.dir' / filename).read_text()
compiled = read(H / 'compiled-layout.json')
assert compiled['passed'] and compiled['integer_layout_only'] and compiled['checks'] > 2000000
slots = compiled['slots']
assert len(slots) == 512 and all(type(x) is int for x in slots)
readers = {}
for wave in range(8):
    for dim_tile in (wave, wave + 8):
        for lane_column in range(16):
            for key in range(16):
                address = (dim_tile * 16 + lane_column) * 24 + key
                readers.setdefault(address, set()).add(wave)
assert len(readers) == 4096 and all(len(owners) == 1 for owners in readers.values())
expected = {key * 264 + dim: (key, dim) for key in range(16) for dim in range(256)}


def inspect(mapping, require_owner):
    addresses = {}
    conflicts = 0
    for index, packet in enumerate(mapping):
        assert 0 <= packet < 528 and packet % 33 < 32
        writer = (index % 256) // 32
        bad = False
        key, first_dim = packet // 33, (packet % 33) * 8
        for offset in range(8):
            address = packet * 8 + offset
            assert address not in addresses
            addresses[address] = (key, first_dim + offset)
            if address in readers and readers[address] != {writer}:
                bad = True
        conflicts += int(bad)
    assert addresses == expected
    assert not require_owner or conflicts == 0
    return conflicts


assert inspect(slots, True) == 0
native = [(index // 32) * 33 + index % 32 for index in range(512)]
assert inspect(native, False) == compiled['native_conflicting_packets'] == 316
refused = []
for case in ('native-without-block-barrier', 'duplicate', 'K-padding', 'out-of-range', 'cross-wave-swap'):
    damaged = list(slots)
    if case == 'native-without-block-barrier':
        damaged = native
    elif case == 'duplicate':
        damaged[0] = damaged[1]
    elif case == 'K-padding':
        damaged[0] = 32
    elif case == 'out-of-range':
        damaged[0] = 528
    elif case == 'cross-wave-swap':
        damaged[0], damaged[32] = damaged[32], damaged[0]
    try:
        inspect(damaged, True)
    except AssertionError:
        refused.append(case)
    else:
        raise AssertionError('Invalid staging ownership accepted: ' + case)
within_wave = list(slots)
within_wave[0], within_wave[1] = within_wave[1], within_wave[0]
assert inspect(within_wave, True) == 0
free_packets = sum(not any(packet * 8 + offset in readers for offset in range(8)) for packet in slots)
assert free_packets == 160
warp_header = Path('/opt/rocm/include/hip/amd_detail/amd_warp_sync_functions.h')
warp_source = warp_header.read_text()
assert '__builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront")' in warp_source
assert '__builtin_amdgcn_wave_barrier()' in warp_source
assert '__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront")' in warp_source
result = dict(passed=True, GPU_used=False, integer_layout_only=True,
              executed_CTest_JUnit_sha256=sha(H / 'ctest.xml'),
              actual_compiled_map_sha256=sha(H / 'compiled-layout.json'),
              independently_enumerated_PV_read_half_cells=4096,
              K_packets=512, K_half_cells=4096, packets_per_thread=2,
              packets_in_unread_V_padding=free_packets,
              native_cross_wave_conflicting_packets=316, candidate_cross_wave_conflicting_packets=0,
              all_K_coordinates_and_packet_coverage_exact=True,
              no_lookup_table_required=True, logical_K_bytes_per_tile=8192,
              unchanged_logical_V_bytes_per_tile=8192, logical_KV_request_ratio=1.0,
              physical_DRAM_traffic_measured=False, new_LDS_storage_required_by_map=0,
              negative_controls=refused, valid_same_wave_permutation_accepted=True,
              installed_HIP_wave_sync_header=dict(path=str(warp_header), sha256=sha(warp_header)),
              primary_references=['https://llvm.org/docs/AMDGPUMemoryModel.html',
                                  'https://llvm.org/docs/AMDGPUUsage.html'],
              proof_scope='Integer ownership and identical K-stage coordinates; not compiled GPU memory ordering or numerical/performance qualification',
              next_required_proof='Shared-body private kernel, retained post-K block barrier, wave synchronization lowering/ISA, full GPU outputs/graphs and complete operator timings',
              block_barrier_replacement_compiled=False, GPU_numerics_verified=False,
              performance_assessed=False, default_changed=False,
              checker_source_sha256=sha(Path(__file__)))
(H / 'layout-proof.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k: result[k] for k in ('passed', 'GPU_used', 'K_packets',
      'native_cross_wave_conflicting_packets', 'candidate_cross_wave_conflicting_packets',
      'logical_KV_request_ratio', 'negative_controls', 'block_barrier_replacement_compiled')}))
