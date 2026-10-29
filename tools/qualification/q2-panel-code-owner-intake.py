# SPDX-License-Identifier: MIT
"""Price encoded Q2 address groups and a proposed register-ownership transpose.

Pure host address/label arithmetic. No GPU execution, numerical kernel,
model inference, measured memory transactions, or causal timing conclusion.
"""
import collections
import ctypes
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / "evidence/q2-ar-prefill-recovery-20261019/q2-panel-code-owner-intake"
HOME.mkdir(exist_ok=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


preparation = ROOT / "docs/development/validation/qwen-q2-panel-row-coordinate-preparation-2026-10-29.json"
receipt = json.loads(preparation.read_bytes())
component_path = ROOT / "docs/development/validation/qwen-q2-panel-row-component-2026-10-29.json"
component = json.loads(component_path.read_bytes())
assert component["passed"] and component["independent_saved_array_CPU_replay_exact"]
assert component["timing"]["pairs"] == 12 and component["timing"]["favorable_pairs"] == 0
isa_path = ROOT / "evidence/q2-ar-prefill-recovery-20261019/r564-q2-panel-row-coordinates/ISA-proof.json"
assert sha(isa_path) == receipt["ISA_record_sha256"]
isa = json.loads(isa_path.read_bytes())
for entry in isa["entries"].values():
    assert sha(ROOT / entry["image_path"]) == entry["image_sha256"]
    assert entry["semantic_operations"]["global_load_u8"] == 16
    assert entry["semantic_operations"]["global_load_b32"] == 17
formats = (ROOT / "kernels/hip/quantized_formats.hpp").read_text()
end = formats.index("} block_q2_K;")
block_definition = formats[formats.rfind("typedef struct {", 0, end):end]
assert "uint8_t scales[QK_K/16]" in block_definition
assert "uint8_t qs[QK_K/4]" in block_definition and "ggml_half2 dm;" in block_definition
assert "#define QK_K 256" in formats

command = ["cc", "-std=c17", "-O2", "-shared", "-fPIC", "-Itools/qualification",
           "tools/qualification/q2-panel-code-owner-addresses.c", "-o", str(HOME / "addresses.so")]
built = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
(HOME / "compile.json").write_text(json.dumps(dict(argv=command, actual_exit_code=built.returncode,
                                                 stdout=built.stdout, stderr=built.stderr), indent=2) + "\n")
assert built.returncode == 0
library = ctypes.CDLL(str(HOME / "addresses.so"))
load = library.lie_qualify_q2_code_owner_addresses
load.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                 ctypes.POINTER(ctypes.c_uint32)]
load.restype = ctypes.c_int
buffer = (ctypes.c_uint32 * 12)()


def addresses(row, sb, word):
    assert load(row, sb, word, buffer) == 1
    return tuple(buffer)


def transpose(registers, bits=(1, 2), offset=4, wrong_send=False):
    """Swap two row-index bits with two register-index bits, within 16 lanes."""
    for bit in bits:
        old = registers
        registers = [list(row) for row in old]
        for lane in range(16):
            high = bool((lane // 4) & bit)
            peer = lane ^ (bit * offset)
            for lo in range(4):
                if lo & bit:
                    continue
                hi = lo | bit
                peer_high = bool((peer // 4) & bit)
                send_hi = not peer_high if not wrong_send else peer_high
                incoming = old[peer][hi if send_hi else lo]
                registers[lane][lo] = incoming if high else old[lane][lo]
                registers[lane][hi] = old[lane][hi] if high else incoming
    return registers


# Distinct byte labels expose wrong lane, word, row and register ownership.
labels = [[(lane // 4, plane, lane % 4) for plane in range(4)] for lane in range(16)]
expected = [[(row, lane // 4, lane % 4) for row in range(4)] for lane in range(16)]
assert transpose(labels) == expected
assert transpose(labels, bits=(1,)) != expected
assert transpose(labels, offset=1) != expected
assert transpose(labels, wrong_send=True) != expected
for row, sb, word in [(512 * 2560, 0, 0), (0, 3, 0), (0, 0, 16)]:
    for i in range(12):
        buffer[i] = 0xBAADF00D
    assert load(row, sb, word, buffer) == 0
    assert list(buffer) == [0xBAADF00D] * 12
assert load(0, 0, 0, None) == 0

sector_sizes = (32, 64, 128)
stats = {layout: {size: collections.defaultdict(list) for size in sector_sizes}
         for layout in ("native", "current_panel", "proposed_code_owner")}
transpose_values = 0
for row0 in range(0, 2560, 4):
    groups = {layout: [] for layout in stats}
    for iteration in range(2):
        cached = {}
        for output_row in range(4):
            fields = [[], [], [], [], [], []]
            native_fields = [[], [], [], [], [], []]
            for lane in range(32):
                sb = lane // 16 + iteration * 2
                if sb >= 3:
                    continue
                word = lane % 16
                value = addresses(row0 + output_row, sb, word)
                cached[(output_row, sb, word)] = value
                # The final expert has the same address-group geometry: its
                # complete encoded extent is aligned to every priced size.
                far = addresses(511 * 2560 + row0 + output_row, sb, word)
                assert all(b - a == 511 * 645120 for a, b in zip(value, far))
                for field in range(6):
                    width = 4 if field < 2 else 1
                    native_fields[field].append((value[field], width))
                    fields[field].append((value[6 + field], width))
            for field in range(6):
                name = "code" if field == 0 else "dm" if field == 1 else "scale"
                groups["native"].append((name, native_fields[field]))
                groups["current_panel"].append((name, fields[field]))
                if field != 0:
                    groups["proposed_code_owner"].append((name, fields[field]))
        for plane in range(4):
            reads = []
            for lane in range(32):
                sb = lane // 16 + iteration * 2
                if sb >= 3:
                    continue
                row = lane % 16 // 4
                word = plane * 4 + lane % 4
                reads.append((cached[(row, sb, word)][6], 4))
            groups["proposed_code_owner"].append(("code", reads))
        for half in range(2 if iteration == 0 else 1):
            sb = half + iteration * 2
            registers = [[cached[(lane // 4, sb, plane * 4 + lane % 4)][6]
                          for plane in range(4)] for lane in range(16)]
            wanted = [[cached[(row, sb, lane)][6] for row in range(4)] for lane in range(16)]
            assert transpose(registers) == wanted
            transpose_values += 64
    originals = {layout: {byte for _, loads in field_groups
                         for address, width in loads for byte in range(address, address + width)}
                 for layout, field_groups in groups.items()}
    assert len(originals["native"]) == len(originals["current_panel"]) == 1008
    assert originals["current_panel"] == originals["proposed_code_owner"]
    requested = {layout: sum(width for _, loads in field_groups for _, width in loads)
                 for layout, field_groups in groups.items()}
    assert set(requested.values()) == {2304}
    for layout, field_groups in groups.items():
        for size in sector_sizes:
            total = 0
            union = set()
            per_field = collections.Counter()
            for field, loads in field_groups:
                touched = {byte // size for address, width in loads
                           for byte in range(address, address + width)}
                total += len(touched)
                union.update(touched)
                per_field[field] += len(touched)
            stats[layout][size]["total"].append(total)
            stats[layout][size]["whole_wave_union"].append(len(union))
            for field, value in per_field.items():
                stats[layout][size][field].append(value)


def summarize(values):
    return dict(mean=statistics.mean(values), minimum=min(values), maximum=max(values))


sources = ["tools/qualification/q2-panel-code-owner-addresses.c",
           "tools/qualification/q2-panel-code-owner-intake.py",
           "tools/qualification/q2-panel-row-coordinates.h", "tools/qualification/q2-panel-native-load.h",
           "tools/qualification/q2-weight-panel-map.h", "kernels/hip/quantized_dot.hpp",
           "kernels/hip/packed_dot.hpp", "kernels/hip/quantized_formats.hpp", "kernels/hip/qwen_flash/moe_vector.hpp",
           "kernels/hip/qwen_flash/moe_layout.hpp"]
result = dict(schema="synapse-lie.q2-panel-code-owner-intake.v1", passed=True,
              evidence_level="SOURCE_ADDRESS_GROUPS_AND_REGISTER_LABELS_ONLY",
              GPU_used=False, CPU_model_forward=False, model_inference=False,
              new_kernel_implemented=False, performance_measured=False,
              hardware_transactions_measured=False, causal_timing_conclusion=False,
              rows=2560, physical_K=768, logical_K=640, wave=32, rows_per_wave=4,
              row_tiles=640, physical_superblocks=3, experts_checked=[0, 511],
              source_requested_bytes_per_wave=2304, distinct_weight_bytes_per_wave=1008,
              original_K_padding_retained=True, transposed_word_owners_checked=transpose_values,
              wrong_transpose_networks_rejected=3, invalid_address_calls_rejected=4,
              symbolic_group_sizes_bytes=list(sector_sizes),
              address_groups={layout: {str(size): {field: summarize(values) for field, values in fields.items()}
                                      for size, fields in sizes.items()} for layout, sizes in stats.items()},
              proposed_communication=dict(stages=2, scalar_shuffle_operations_per_lane_per_K_iteration=4,
                                          scalar_select_operations_per_lane_per_K_iteration=12,
                                          scope="Within each active16-lane superblock half; unchanged math needs the original lane/row word after the transpose.",
                                          compiled_cost_measured=False,
                                          risks=["Additional integer/shuffle instructions and temporaries", "Longer live code fragments/register allocation", "Cache reuse can erase source address-group differences"]),
              existing_ISA={role: dict(image_sha256=e["image_sha256"], resources=isa["resources"][role],
                                       global_operations={op: count for op, count in e["semantic_operations"].items()
                                                          if op.startswith("global_")})
                            for role, e in isa["entries"].items()},
              ISA_receipt=str(isa_path.relative_to(ROOT)), ISA_receipt_sha256=sha(isa_path),
              preparation_receipt=str(preparation.relative_to(ROOT)), preparation_receipt_sha256=sha(preparation),
              existing_component_receipt=str(component_path.relative_to(ROOT)),
              existing_component_receipt_sha256=sha(component_path),
              existing_component_latency_delta_percent=component["timing"]["latency_delta_percent"],
              source_sha256={path: sha(ROOT / path) for path in sources},
              host_address_library_sha256=sha(HOME / "addresses.so"),
              normal_default_changed=False, MTP_optimization_paused=True,
              next="After R570 decision, assess this distinct encoded-load ownership axis against dominant-family priorities before any kernel/qualifier/GPU plan. Existing R563/R565 variants are not rerun.")
(HOME / "result.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(passed=True, source_only=True, transposed_word_owners_checked=transpose_values,
                      normal_default_changed=False)))
