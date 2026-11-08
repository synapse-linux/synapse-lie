# SPDX-License-Identifier: MIT
"""Bind a pinned normal Q8 artifact to saved HSA image bytes, CPU-only.

The enclosing admitted case owns process/command/receipt provenance. This
reader checks byte custody only and never upgrades that to a launch claim.
"""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent

# Normal delivery keeps the original vector module for MTP/native fallbacks;
# the private symmetric CU probe used a different, separate image.
NATIVE_FALLBACK_IMAGE = 'c01bc61e12889382d01573c2415f58657a8167df43316b580074cce74658844e'
HINT_SYMBOL = '_ZN3lie8qwen_hip6vectorL28mul_mat_vec_q8_k_weight_hintEPKNS_11hip_formats10block_q8_0EPKNS2_10block_q8_1EPf'
HINT_FUNCTION = '69674ee0510df7ddb596161a7632e963d655b8d1eba0266d8cce3ad295c70547'


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def pin(value):
    require(isinstance(value, str) and len(value) == 64 and
            all(c in '0123456789abcdef' for c in value), 'Invalid code artifact digest')
    return value


def bounded(path, maximum, *, ELF=False):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= maximum,
            'Missing, linked or oversized code/input artifact')
    if ELF:
        with path.open('rb') as stream:
            require(stream.read(4) == b'\x7fELF', 'Expected compiled ELF code, not model payload')
    return path.read_bytes()


def loaded_images(directory, expected, *, mtp):
    """Compare complete saved HSA storage, not just a matching prefix."""
    require(type(mtp) is bool and isinstance(expected, dict) and set(expected) == {'native', 'hint'},
            'Invalid normal Q8 image roles')
    require(all(isinstance(v, bytes) for v in expected.values()) and
            expected['native'].startswith(b'\x7fELF') and expected['hint'].startswith(b'\x7fELF') and
            expected['native'] != expected['hint'], 'Native and hint code roles must be distinct')
    directory = Path(directory)
    report = json.loads(bounded(directory / 'loaded-codeobjects.json', 65536))
    require(report.get('passed') is True and type(report.get('memory_objects_observed')) is int and
            report['memory_objects_observed'] > 0, 'Missing actual HSA memory-object observation')
    rows = report.get('targets')
    require(isinstance(rows, list) and len(rows) == 2 and
            [row.get('name') for row in rows] == ['parent', 'candidate'], 'Wrong or duplicated capture roles')
    roles = {'parent': 'native', 'candidate': 'native' if mtp else 'hint'}
    evidence = {}
    for row in rows:
        name = row['name'];wanted = expected[roles[name]]
        require(type(row.get('expected_prefix_bytes')) is int and
                type(row.get('loaded_storage_bytes')) is int and
                row['expected_prefix_bytes'] == row['loaded_storage_bytes'] == len(wanted),
                'Capture extent differs from the complete bound image')
        declared = bounded(directory / ('expected-' + name + '.hsaco'), 16 * 1024**2, ELF=True)
        actual = bounded(directory / ('loaded-' + name + '-storage.hsaco'), 64 * 1024**2, ELF=True)
        require(declared == actual == wanted, 'Loaded code bytes differ from the pinned normal artifact')
        evidence[name] = dict(source_role=roles[name], bytes=len(actual), sha256=digest(actual))
    return dict(loaded_storage_matches_bound_images=True, targets=evidence,
        distinct_bound_images=1 if mtp else 2, hint_loaded_required=not mtp,
        capture_origin_verified_by_this_reader=False, GPU_launch_verified=False)


def artifact_images(binary, contract_path, receipt_path, output, *,
                    binary_sha256, contract_sha256, receipt_sha256, native_image_sha256):
    """Artifact pins must come from the enclosing frozen, verified build scope."""
    binary_raw = bounded(binary, 128 * 1024**2, ELF=True)
    contract_raw = bounded(contract_path, 4 * 1024**2)
    receipt_raw = bounded(receipt_path, 4 * 1024**2)
    require(digest(binary_raw) == pin(binary_sha256) and
            digest(contract_raw) == pin(contract_sha256) and
            digest(receipt_raw) == pin(receipt_sha256), 'Frozen normal-artifact pin differs')
    contract, receipt = json.loads(contract_raw), json.loads(receipt_raw)
    require(receipt.get('passed') is True and type(receipt.get('actual_CTests')) is int and
            receipt['actual_CTests'] == 38 and type(receipt.get('numerical_HIP_units_compiled')) is int and
            receipt['numerical_HIP_units_compiled'] == 1,
            'Incomplete public normal-Q8 build receipt')
    for key in ('all38_original_images_exact', 'qualified_hint_function_and_metadata_exact',
                'qualified_hint_descriptor_exact_except_validated_entry',
                'compiled_C17_capability_from_actual_public_provider',
                'shared_bench_server_captured_provider', 'three_MTP_views_preserved'):
        require(receipt.get(key) is True, 'Required original normal-build invariant is absent: ' + key)
    for key in ('GPU_used', 'model_inference', 'actual_normal_model_GPU_test',
                'new_normal_PP_TG', 'normal_artifact_promoted', 'future_grant'):
        require(receipt.get(key) is False, 'Unexpected build/runtime claim: ' + key)
    clients = receipt.get('binaries')
    require(isinstance(clients, dict) and set(clients) == {'bench', 'server', 'captured'} and
            clients['captured'].get('sha256') == binary_sha256 and
            type(clients['captured'].get('bytes')) is int and
            clients['captured']['bytes'] == len(binary_raw), 'Wrong actual captured normal client')
    original = contract.get('original38_image_sha256')
    require(isinstance(original, list) and len(original) == 38, 'Missing original complete-image catalog')
    for value in original: pin(value)
    native = pin(native_image_sha256);hint = pin(receipt.get('normal_hint_image_sha256'))
    require(native == NATIVE_FALLBACK_IMAGE and original.count(native) == 1 and native != hint and hint not in original,
            'Native/hint identities are not distinct original and added images')
    require(contract.get('hint_symbol') == HINT_SYMBOL and
            contract.get('qualified_hint_function_sha256') == receipt.get('qualified_hint_function_sha256') == HINT_FUNCTION and
            type(contract.get('qualified_hint_function_bytes')) is int and contract['qualified_hint_function_bytes'] == 1032,
            'Wrong selected qualified Q8 function identity')
    output = Path(output);output.mkdir(exist_ok=False)
    images = extract_codeobjects(Path(binary), output / 'embedded-images')
    raw_images = [bounded(path, 16 * 1024**2, ELF=True) for path in images]
    hashes = [digest(raw) for raw in raw_images]
    require(len(hashes) == 39 and Counter(hashes) == Counter(original) + Counter([hint]),
            'Actual normal binary does not contain the complete bound39 images')
    _, size, body = function_extent(images[hashes.index(hint)], HINT_SYMBOL)
    require(size == 1032 and digest(body) == HINT_FUNCTION, 'Actual bound hint function bytes differ')
    selected = {role: raw_images[hashes.index(value)] for role, value in [('native', native), ('hint', hint)]}
    result = dict(passed=True, normal_artifact_bytes_bound=True, binary_sha256=binary_sha256,
        contract_sha256=contract_sha256, build_receipt_sha256=receipt_sha256,
        complete_embedded_images=39,
        original_build_retirement_checked_by_this_reader=False,
        actual_process_origin_checked_by_this_reader=False, hint_dispatch_exclusion_checked=False,
        GPU_launch_verified=False, numerical_GPU_qualified=False, performance_assessed=False,
        quality_assessed=False, normal_artifact_promoted=False, new_GPU_work=False, future_grant=False)
    return result, selected


def check(binary, contract_path, receipt_path, captures, output, *,
          binary_sha256, contract_sha256, receipt_sha256, native_image_sha256, mtp):
    require(type(mtp) is bool, 'Invalid MTP regime')
    result, selected = artifact_images(binary, contract_path, receipt_path, output,
        binary_sha256=binary_sha256, contract_sha256=contract_sha256,
        receipt_sha256=receipt_sha256, native_image_sha256=native_image_sha256)
    result.update(capture=loaded_images(captures, selected, mtp=mtp),
                  mode='mtp' if mtp else 'ordinary-ar')
    (Path(output) / 'byte-custody.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('binary', 'contract', 'receipt', 'captures', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    for name in ('binary-sha256', 'contract-sha256', 'receipt-sha256', 'native-image-sha256'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--mtp', action='store_true')
    args = parser.parse_args()
    print(json.dumps(check(args.binary, args.contract, args.receipt, args.captures, args.output,
        binary_sha256=args.binary_sha256, contract_sha256=args.contract_sha256,
        receipt_sha256=args.receipt_sha256, native_image_sha256=args.native_image_sha256, mtp=args.mtp)))
