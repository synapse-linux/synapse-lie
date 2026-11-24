# SPDX-License-Identifier: MIT
"""Inspect the exact retained R888 host objects; never execute a model or GPU.

ELF text and relocation equality narrows a build delta. It does not prove equal
dynamic work, data contents, scheduling, latency, or the cause of a PP guard.
"""
import collections
import hashlib
import json
from pathlib import Path
import struct
import subprocess


ROOT = Path(__file__).resolve().parents[3]
E = ROOT / 'evidence/q2-ar-prefill-recovery-20261019'
H = Path(__file__).resolve().parent / 'host-audit-recovered'
CONTROL = E / ('r790-mtp-matrix-views-normal-build-r2/'
               'lie-mtp-matrix-views-normal-build-20261106-r790/workspace')
CANDIDATE = E / ('r886-q8-weight-hint-normal-build-retry/'
                 'lie-q8-weight-hint-normal-build-20261108-r886/workspace')
PARENT = E / ('r816-q8-selective-model-build/'
              'lie-q8-selective-model-build-20261106-r816/workspace/inputs')


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def pin(path):
    return dict(path=str(path.relative_to(ROOT)), bytes=path.stat().st_size,
                sha256=sha(path.read_bytes()))


def checked(path, expected):
    raw = path.read_bytes()
    if sha(raw) != expected:
        raise ValueError('Retained artifact changed: ' + str(path))
    return raw


def extent(raw, offset, size):
    if offset < 0 or size < 0 or offset + size > len(raw):
        raise ValueError('Truncated ELF extent')
    return raw[offset:offset + size]


def string(raw, offset):
    if not 0 <= offset < len(raw):
        raise ValueError('String offset outside table')
    end = raw.find(b'\0', offset)
    if end < offset:
        raise ValueError('Unterminated ELF string')
    return raw[offset:end].decode('ascii')


def functions(raw):
    """Sized x86-64 ET_REL function text, including semantic relocation keys."""
    if len(raw) < 64 or raw[:6] != b'\x7fELF\x02\x01':
        raise ValueError('Expected ELF64 little endian host object')
    if struct.unpack_from('<HH', raw, 16) != (1, 62):
        raise ValueError('Expected relocatable x86-64 host object')
    start = struct.unpack_from('<Q', raw, 40)[0]
    stride, count, names_index = struct.unpack_from('<HHH', raw, 58)
    if stride != 64 or not 0 < names_index < count:
        raise ValueError('Invalid ELF section table')
    extent(raw, start, stride * count)
    sections = [struct.unpack_from('<IIQQQQIIQQ', raw, start + i * stride)
                for i in range(count)]
    section_names = sections[names_index]
    strings = extent(raw, section_names[4], section_names[5])
    names = [string(strings, s[0]) for s in sections]
    tables = {}
    for i, section in enumerate(sections):
        if section[1] != 2:
            continue
        if section[9] != 24 or section[5] % 24 or not 0 < section[6] < count:
            raise ValueError('Invalid ELF symbol table')
        table_strings = sections[section[6]]
        if table_strings[1] != 3:
            raise ValueError('Invalid ELF symbol string table')
        text = extent(raw, table_strings[4], table_strings[5])
        symbols = []
        body = extent(raw, section[4], section[5])
        for at in range(0, len(body), 24):
            name, info, _, index, value, size = struct.unpack_from('<IBBHQQ', body, at)
            label = string(text, name)
            if not label and info & 15 == 3 and index < count:
                label = names[index]
            symbols.append((label, info, index, value, size))
        tables[i] = symbols
    relocations = collections.defaultdict(list)
    for section in sections:
        if section[1] not in (4, 9) or not 0 < section[7] < count:
            continue
        if not sections[section[7]][2] & 4:
            continue
        if (section[1] != 4 or section[9] != 24 or section[5] % 24 or
                section[6] not in tables):
            raise ValueError('Unsupported executable-section relocation table')
        body = extent(raw, section[4], section[5])
        for at in range(0, len(body), 24):
            offset, info, addend = struct.unpack_from('<QQq', body, at)
            symbol_index = info >> 32
            if symbol_index >= len(tables[section[6]]):
                raise ValueError('Relocation symbol outside table')
            target = tables[section[6]][symbol_index]
            relocations[section[7]].append((offset, info & 0xffffffff,
                                           target[0], addend))
    out = {}
    for table in tables.values():
        for label, info, index, value, size in table:
            if info & 15 != 2 or not size or not 0 < index < count:
                continue
            section = sections[index]
            if section[1] != 1 or not section[2] & 4:
                raise ValueError('Function outside executable PROGBITS')
            if value + size > section[5]:
                raise ValueError('Function exceeds section extent')
            code = extent(raw, section[4] + value, size)
            relocs = [(at - value, kind, name, addend)
                      for at, kind, name, addend in relocations[index]
                      if value <= at < value + size]
            record = dict(bytes=size, text_sha256=sha(code), relocations=relocs)
            if not label or label in out:
                raise ValueError('Missing or duplicate function symbol')
            out[label] = record
    if not out:
        raise ValueError('No sized host functions extracted')
    return out


def archive(path):
    names = subprocess.check_output(['ar', 't', str(path)], text=True).splitlines()
    if not names or len(names) != len(set(names)):
        raise ValueError('Empty or ambiguous archive member inventory')
    return {name: subprocess.check_output(['ar', 'p', str(path), name]) for name in names}


def inventory(raw, output):
    output.write_bytes(raw)
    extracted = functions(raw)
    nm = subprocess.check_output(['nm', '--format=posix', '--defined-only',
                                  '--print-size', str(output)], text=True)
    independent = {}
    for line in nm.splitlines():
        fields = line.split()
        if len(fields) == 4 and fields[1] in ('T', 't', 'W', 'w'):
            size = int(fields[3], 16)
            if size:
                independent[fields[0]] = size
    if {name: row['bytes'] for name, row in extracted.items()} != independent:
        raise ValueError('ELF extent inventory disagrees with independent nm sizes')
    return extracted


def main():
    H.mkdir(exist_ok=False)
    plan = read(H.parent / 'window-plan.json')
    ca = read(E / 'r790-mtp-matrix-views-normal-build-r2/contract.json')
    cb = read(CANDIDATE / 'contract.json')
    ra_path, rb_path = CONTROL / 'build-receipt.json', CANDIDATE / 'build/build-receipt.json'
    rb = read(rb_path)
    checked(rb_path, plan['build_proof_sha256'])
    checked(CONTROL / 'build/model/synapse-lie-bench-captured',
            plan['staged_sha256']['fixture-control'])
    checked(CANDIDATE / 'build/model/synapse-lie-bench-captured',
            plan['staged_sha256']['fixture-candidate'])
    inputs_a = {row['path']: row for row in ca['retained_link_inputs']}
    inputs_b = {row['path']: row for row in cb['retained_link_inputs']}
    shared = sorted(inputs_a.keys() & inputs_b.keys())
    if any(inputs_a[path] != inputs_b[path] for path in shared):
        raise ValueError('Shared retained link inputs differ')
    roles = {}
    all_functions = {}
    for role, expected in cb['archives'].items():
        old = (CONTROL / 'build/model/libgufo_qwen38_flash_next.a' if role == 'model'
               else PARENT / Path(expected['path']).name)
        new = CANDIDATE / rb['archives'][role]['path']
        checked(old, expected['sha256'])
        checked(new, rb['archives'][role]['sha256'])
        before, after = archive(old), archive(new)
        if before.keys() - after.keys():
            raise ValueError('Original archive member removed')
        changed = [name for name in after if name not in before or before[name] != after[name]]
        if set(changed) != set(cb['expected_changed_members'][role]):
            raise ValueError('Changed archive members disagree with frozen recipe')
        members = {}
        for name in changed:
            a = inventory(before[name], H / (role + '-control-' + name)) if name in before else {}
            b = inventory(after[name], H / (role + '-candidate-' + name))
            common = a.keys() & b.keys()
            altered = [symbol for symbol in common if a[symbol] != b[symbol]]
            detail = dict(control=a, candidate=b, changed=sorted(altered),
                          added=sorted(b.keys() - a.keys()), removed=sorted(a.keys() - b.keys()))
            all_functions[role + '/' + name] = detail
            members[name] = dict(control_sha256=sha(before[name]) if name in before else None,
                                 candidate_sha256=sha(after[name]),
                                 control_functions=len(a), candidate_functions=len(b),
                                 identical_text_and_relocations=len(common) - len(altered),
                                 changed_functions=sorted(altered), added=detail['added'],
                                 removed=detail['removed'])
        roles[role] = dict(control=pin(old), candidate=pin(new),
                           control_members=len(before), candidate_members=len(after),
                           total_members=len(after), unchanged_members=len(after) - len(changed),
                           changed_members=members)
    for body in (b'', b'\x7fELF\x02\x01' + b'\0' * 58):
        try:
            functions(body)
        except ValueError:
            pass
        else:
            raise ValueError('Malformed ELF negative control did not reject')
    detail_path = H / 'functions.json'
    detail_path.write_text(json.dumps(all_functions, indent=2) + '\n')
    out = dict(passed=True, schema='lie.normal-q8-host-audit.v1',
               plan_sha256=sha((H.parent / 'window-plan.json').read_bytes()),
               source_sha256=sha(Path(__file__).read_bytes()),
               build_receipts=[pin(ra_path), pin(rb_path)],
               shared_retained_link_inputs=len(shared), shared_inputs_exact=True,
               archives=roles, function_inventory=pin(detail_path),
               independent_nm_size_inventory_exact=True, malformed_ELF_controls=2,
               PP_guard_cause_isolated=False, dynamic_call_counts_measured=False,
               host_performance_measured=False, GPU_used=False, new_GPU_window=False,
               normal_default_changed=False, future_grant=False,
               limits=['Static sized host function text and relocation inventory only',
                       'Equal code does not prove equal dynamic data, execution or timing',
                       'The new GPU hint replaces the native CU image for decode only',
                       'Existing R888 PP guard remains open; no timing closure'])
    (H / 'summary.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(dict(passed=True, archives={role: dict(
        members=row['total_members'], unchanged=row['unchanged_members'],
        changed={name: dict(common_exact=v['identical_text_and_relocations'],
                           changed=len(v['changed_functions']), added=len(v['added']),
                           removed=len(v['removed']))
                 for name, v in row['changed_members'].items()})
        for role, row in roles.items()}, GPU_used=False)), flush=True)


if __name__ == '__main__':
    main()
