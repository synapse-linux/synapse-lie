# SPDX-License-Identifier: MIT
"""Project the shared attention source onto the previously qualified sparse body."""
import hashlib

SOURCE_SHA256='c3bae420e92678a22b568549f3e45887040ffd0566cbbaff9512a40ab5c72384'
DENSE_SOURCE_SHA256='26987aca99b6046b344a374c2aec91add0daa0b860f4b16116386115e838e216'

_PACKED = b"defined(LIE_QWEN_PACKED_DENSE_V_BODY)"


def native_values(source):
    """Keep the native side of each packed-V-only preprocessor branch."""
    lines = []
    native = None
    depth = 0
    for line in source.splitlines(keepends=True):
        directive = line.strip()
        if native is None:
            if directive in (b"#if " + _PACKED, b"#if !" + _PACKED):
                native = directive.startswith(b"#if !")
                continue
        elif directive.startswith(b"#if"):
            depth += 1
        elif directive == b"#endif":
            if depth == 0:
                native = None
                continue
            depth -= 1
        elif directive == b"#else" and depth == 0:
            native = not native
            continue
        if native is not False:
            lines.append(line)
    assert native is None
    return b"".join(lines)


def qualified_sparse_source(source):
    source = native_values(source)
    # Restore the R780 sparse signature and exact body from the source that
    # also instantiates ordered dense PP2048. Keep both source digests pinned.
    if hashlib.sha256(source).hexdigest()==DENSE_SOURCE_SHA256:
        signature = b'kMaskCapacity = kWmmaMaxMaskWords,\n         bool kOrderedDenseK16 = false>'
        assert source.count(signature)==1
        source=source.replace(signature,b'kMaskCapacity = kWmmaMaxMaskWords>',1)
        for dense in (
            b'  static_assert(!kOrderedDenseK16 || (!kPackHeads && !kLateV &&\n'
            b'                kQueryRows == 16 && kKeys == 16));\n',
            b'    if constexpr (kOrderedDenseK16) {\n'
            b'      // The admission plan selects a complete first PP2048 chunk.\n'
            b'      // Each 16-query group ends at a complete, consecutive K16 tile.\n'
            b'      tile.block[0] = b;\n'
            b'      tile.count = b < n_blocks ? kBlocksPerTile : 0;\n'
            b'      return b + tile.count;\n'
            b'    }\n',
            b'    if constexpr (kOrderedDenseK16) {\n'
            b'      return tile.block[0] * ratio + r;\n'
            b'    }\n',
        ):
            assert source.count(dense)==1
            source=source.replace(dense,b'',1)
    assert hashlib.sha256(source).hexdigest()==SOURCE_SHA256,'Selected attention changed'
    return source

