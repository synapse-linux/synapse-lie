# SPDX-License-Identifier: MIT
"""Byte-checked static instruction packets inside one AMDGPU ELF function.

llvm-objdump --disassemble-symbols can print alignment padding beyond st_size.
Instruction inventory must use the ELF extent, not the next symbol or the first
s_endpgm: a function can contain several return blocks. This does not measure
dynamic instruction execution, occupancy, DRAM traffic or performance.
"""
import collections
import hashlib
import re
import struct
from pathlib import Path

from hip_codeobjects import codeobject_spans


def _symbol_extent(codeobject, symbol, symbol_type, required_flags):
    raw = Path(codeobject).read_bytes()
    spans = codeobject_spans(raw)
    if len(spans) != 1 or spans[0][0] != 0:
        raise ValueError('Expected one standalone AMDGPU ELF')
    offset = struct.unpack_from('<Q', raw, 40)[0]
    entry, count = struct.unpack_from('<HH', raw, 58)
    sections = [struct.unpack_from('<IIQQQQIIQQ', raw, offset + i * entry)
                for i in range(count)]
    found = []
    for table in sections:
        if table[1] not in (2, 11):
            continue
        if table[9] != 24 or table[5] % 24 or not 0 <= table[6] < count:
            raise ValueError('Invalid ELF symbol table')
        strings = sections[table[6]]
        if strings[1] != 3:
            raise ValueError('Invalid ELF symbol strings')
        names = raw[strings[4]:strings[4] + strings[5]]
        for at in range(table[4], table[4] + table[5], 24):
            name, info, _, index, address, size = struct.unpack_from('<IBBHQQ', raw, at)
            if info & 15 != symbol_type or not size or not 0 < index < count:
                continue
            if name >= len(names):
                raise ValueError('ELF symbol name exceeds string table')
            end = names.find(b'\0', name)
            if end < name:
                raise ValueError('Unterminated ELF symbol')
            if names[name:end].decode() != symbol:
                continue
            section = sections[index]
            start = section[4] + address - section[3]
            if (section[1] != 1 or section[2] & required_flags != required_flags or
                    start < section[4] or start + size > section[4] + section[5]):
                raise ValueError('Symbol exceeds required ELF section')
            found.append((address, size, raw[start:start + size]))
    if not found or any(row != found[0] for row in found):
        raise ValueError('Missing or ambiguous ELF symbol: ' + symbol)
    return found[0]


def function_extent(codeobject, symbol):
    return _symbol_extent(codeobject, symbol, 2, 4)  # STT_FUNC, SHF_EXECINSTR


def kernel_descriptor(codeobject, symbol):
    """Read a code-object V3+ descriptor and validate its relative entry address.

    LLVM AMDGPUUsage's kernel-descriptor ABI specifies 64 bytes and a signed
    entry offset at bytes16..23. Only that address field may be normalized when
    comparing relocated descriptors. Other bytes include numerical mode bits.
    This is static inspection, not a runtime loader or device qualification.
    """
    entry, _, _ = function_extent(codeobject, symbol)
    address, size, body = _symbol_extent(codeobject, symbol + '.kd', 1, 2)
    if size != 64 or address % 64 or entry % 256:
        raise ValueError('Invalid kernel descriptor size or entry alignment')
    relative = struct.unpack_from('<q', body, 16)[0]
    if address + relative != entry:
        raise ValueError('Kernel descriptor does not point to its exact function')
    return address, body


_INSTRUCTION = re.compile(
    r'^[ \t]*([a-z][a-z0-9_]*)\b[^\n]*?//[ \t]*([0-9A-Fa-f]+):[ \t]*'
    r'([0-9A-Fa-f]{8}(?:[ \t]+[0-9A-Fa-f]{8})*)'
    r'[ \t]*(?:<[^>\n]+>)?[ \t]*$', re.MULTILINE)


def count_function(codeobject, symbol, disassembly):
    start, size, body = function_extent(codeobject, symbol)
    headers = re.findall(r'^([0-9a-fA-F]+) <([^>]+)>:', disassembly, re.MULTILINE)
    if headers != [(f'{start:016x}', symbol)]:
        raise ValueError('Disassembly symbol/address differs from ELF')
    end, cursor = start + size, start
    counts, padding = collections.Counter(), collections.Counter()
    for match in _INSTRUCTION.finditer(disassembly):
        opcode, at, words = match.groups()
        at = int(at, 16)
        encoded = b''.join(struct.pack('<I', int(word, 16)) for word in words.split())
        if at >= end:
            if cursor != end or opcode not in ('s_nop', 's_code_end'):
                raise ValueError('Unexpected instruction outside function extent')
            padding[opcode] += 1
            continue
        if (at != cursor or at + len(encoded) > end or
                body[at - start:at - start + len(encoded)] != encoded):
            raise ValueError('Disassembly does not exactly cover ELF function bytes')
        if opcode == 's_code_end':
            raise ValueError('Padding sentinel inside declared function extent')
        counts[opcode] += 1
        cursor += len(encoded)
    if cursor != end or not counts or not counts['s_endpgm']:
        raise ValueError('Incomplete function disassembly or missing kernel return')
    return dict(symbol=symbol, address=start, byte_size=size,
                code_sha256=hashlib.sha256(body).hexdigest(),
                instruction_packets=sum(counts.values()), instructions=dict(counts),
                excluded_padding_packets=sum(padding.values()),
                excluded_padding=dict(padding), full_function_byte_coverage=True,
                scope='Static ELF function packets; includes all return blocks, excludes trailing alignment')
