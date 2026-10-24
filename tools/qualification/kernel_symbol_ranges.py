# SPDX-License-Identifier: MIT
"""Resolve captured kernel PCs with verified ELF ranges, never nearest ftrace names.

The complete installed kernel ELF supplies the ranges. The same-boot ftrace
addresses are relocation witnesses only. Their recorded mcount locations can
follow ENDBR, so a function-entry offset must not be guessed or rounded away.
Loaded modules/JIT programs outside these ELF ranges remain unresolved.
"""
import bisect
import collections
import hashlib
import struct


def build_id(notes):
    """Read the unique GNU build ID from little-endian, four-byte-aligned notes."""
    at = 0
    ids = []
    while at < len(notes):
        if at + 12 > len(notes):
            raise ValueError('truncated ELF note header')
        n, d, kind = struct.unpack_from('<III', notes, at)
        at += 12
        name_end = at + n
        desc_begin = at + ((n + 3) & ~3)
        desc_end = desc_begin + d
        end = desc_begin + ((d + 3) & ~3)
        if end > len(notes):
            raise ValueError('truncated ELF note payload')
        if notes[at:name_end] == b'GNU\0' and kind == 3:
            if not d:
                raise ValueError('empty GNU build ID')
            ids.append(notes[desc_begin:desc_end].hex())
        at = end
    if len(ids) != 1:
        raise ValueError('missing or ambiguous GNU build ID')
    return ids[0]


class Ranges:
    """Index explicit nonempty executable ranges, retaining real aliases."""
    def __init__(self, symbols, sections):
        by_section = {s['index']: s for s in sections}
        if len(by_section) != len(sections):
            raise ValueError('duplicate ELF section')
        ranges = []
        for name, value, size, kind, section in symbols:
            if (not isinstance(name, str) or not name or any(c.isspace() for c in name) or
                    type(value) is not int or type(size) is not int or
                    value < 0 or size < 0 or value + size > 2**64 or
                    kind not in ('STT_FUNC', 'STT_NOTYPE') or section not in by_section):
                raise ValueError('invalid executable symbol')
            sec = by_section[section]
            if (not sec['flags'] & 4 or value < sec['address'] or
                    value + size > sec['address'] + sec['size']):
                raise ValueError('symbol outside executable section')
            if size:
                ranges.append((value, value + size, name, section))
        if not ranges:
            raise ValueError('no explicit executable symbol ranges')
        self.ranges = sorted(set(ranges))
        self.starts = [s[0] for s in self.ranges]
        self.max_ends = []
        end = 0
        for s in self.ranges:
            end = max(end, s[1])
            self.max_ends.append(end)

    def find(self, pc):
        if type(pc) is not int or not 0 <= pc < 2**64:
            raise ValueError('invalid program counter')
        found = []
        i = bisect.bisect_right(self.starts, pc) - 1
        while i >= 0 and self.max_ends[i] > pc:
            s = self.ranges[i]
            if s[0] <= pc < s[1]:
                found.append(s)
            i -= 1
        return found


def qualify(metadata, tracing, expected_boot, expected_btf, minimum_unique=1000):
    if (metadata.get('schema') != 'synapse-lie.kernel-symbol-metadata.v1' or
            metadata.get('boot_id') != expected_boot or tracing.get('boot_id') != expected_boot):
        raise ValueError('kernel metadata from a different boot')
    if (metadata.get('elf_btf_sha256') != expected_btf or
            metadata.get('runtime_btf_sha256') != expected_btf or
            tracing.get('BTF_sha256') != expected_btf):
        raise ValueError('kernel BTF identity mismatch')
    elf_id = build_id(bytes.fromhex(metadata['elf_notes_hex']))
    if elf_id != build_id(bytes.fromhex(metadata['runtime_notes_hex'])):
        raise ValueError('kernel build ID mismatch')
    if hashlib.sha256(tracing['text'].encode()).hexdigest() != tracing.get('sha256'):
        raise ValueError('ftrace metadata hash mismatch')
    ranges = Ranges(metadata['symbols'], metadata['sections'])
    sites_by_name = collections.defaultdict(set)
    locations = metadata['mcount_locations']
    if not locations or len(set(locations)) != len(locations):
        raise ValueError('missing or duplicated mcount sites')
    for pc in locations:
        for _, _, name, _ in ranges.find(pc):
            sites_by_name[name].add(pc)
    unique_shifts = collections.Counter()
    kernel_anchors = []
    modules = 0
    seen = set()
    for line in tracing['text'].splitlines():
        fields = line.split()
        if (len(fields) not in (2, 3) or len(fields[0]) != 16 or
                (len(fields) == 3 and not (fields[2].startswith('[') and fields[2].endswith(']')))):
            raise ValueError('invalid ftrace address record')
        pc, name = int(fields[0], 16), fields[1]
        if not pc or pc >= 2**64 or (pc, name) in seen:
            raise ValueError('invalid or duplicate ftrace witness')
        seen.add((pc, name))
        if len(fields) == 3:
            modules += 1
            continue
        sites = sites_by_name[name]
        if not sites:
            raise ValueError('ftrace name has no ELF mcount site: ' + name)
        kernel_anchors.append((pc, name))
        if len(sites) == 1:
            unique_shifts[pc - next(iter(sites))] += 1
    if len(unique_shifts) != 1 or sum(unique_shifts.values()) < minimum_unique:
        raise ValueError('inconsistent or insufficient kernel relocation witnesses')
    shift = next(iter(unique_shifts))
    for pc, name in kernel_anchors:
        if pc - shift not in sites_by_name[name]:
            raise ValueError('kernel relocation mismatch: ' + name)
    return ranges, shift, dict(build_id=elf_id, kernel_slide=shift,
        unique_named_relocation_witnesses=sum(unique_shifts.values()),
        all_kernel_mcount_witnesses=len(kernel_anchors),
        module_witnesses_not_used=modules, explicit_ranges=len(ranges.ranges),
        no_nearest_symbol_extrapolation=True)


def resolve(ranges, slide, pc):
    if type(pc) is not int or not 0 <= pc < 2**64:
        raise ValueError('invalid captured address')
    local_pc = pc - slide
    found = ranges.find(local_pc) if 0 <= local_pc < 2**64 else []
    boundaries = {(s[0], s[1], s[3]) for s in found}
    if len(boundaries) != 1:
        return dict(address=pc, resolved=False,
                    reason='overlapping ranges' if found else 'outside bounded kernel symbols')
    begin, end, section = next(iter(boundaries))
    return dict(address=pc, resolved=True, aliases=sorted({s[2] for s in found}),
                offset=local_pc-begin, size=end-begin, section=section,
                symbol_address=begin+slide)
