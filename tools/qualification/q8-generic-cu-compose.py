# SPDX-License-Identifier: MIT
"""Reuse the exact selected generic Q8 body, helper and template declaration."""
import hashlib
import json
from pathlib import Path

DECLARATION = 'template<int ncols_dst, bool has_gate, int token_waves = 1, bool ragged = false,'
END = ('\n#if defined(LIE_QWEN_Q8_FIXED6144_DIAGNOSTIC) && LIE_QWEN_Q8_FIXED6144_DIAGNOSTIC\n'
       '// Same numerical body')
BODY_SHA256 = '6233f7803280f820ac56900024ef9d59af44d0b2ea14ee424278c76cf712fa66'
DECLARATION_SHA256 = 'f00f28d478e0357c361728dab3f98f11ada87d938525ed0d8c299f5878a2d25c'
PREFIX_SHA256 = '9d7d75cf481c9d7efbc7983cd6fe3084ab7f9f9b721dd23a43e2ce822899b1c1'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def compose(vector, body):
    source = vector.decode('utf-8')
    if source.count(DECLARATION) != 1 or source.count(END) != 1:
        raise ValueError('Canonical generic Q8 declaration anchors changed')
    start, end = source.index(DECLARATION), source.index(END)
    prefix, declaration = source[:start], source[start:end]
    if digest(prefix.encode()) != PREFIX_SHA256:
        raise ValueError('Canonical generic Q8 include/reduction helper changed')
    if end <= start or digest(declaration.encode()) != DECLARATION_SHA256:
        raise ValueError('Canonical generic Q8 declaration changed')
    if digest(body) != BODY_SHA256:
        raise ValueError('Canonical generic Q8 numerical body changed')
    before, after = 'void mul_mat_vec_q8(', 'void mul_mat_vec_q8_generic_cu('
    if declaration.count(before) != 1 or after in source:
        raise ValueError('Canonical generic Q8 symbol is ambiguous')
    renamed = declaration.replace(before, after)
    if renamed.replace(after, before) != declaration:
        raise ValueError('Canonical generic Q8 declaration reversal failed')
    # Include the actual body at compile time; do not generate a maintained copy.
    generated = (prefix + renamed + '} // namespace lie::qwen_hip::vector\n').encode()
    proof = dict(passed=True, vector_source_sha256=digest(vector),
        canonical_prefix_sha256=digest(prefix.encode()),
        canonical_declaration_sha256=digest(declaration.encode()),
        canonical_body_sha256=digest(body), generated_sha256=digest(generated),
        declaration_inverse_exact=True, numerical_body_direct_include=True,
        compiler_axis='-mcumode', original_Q8_0_Q8_1_F32_preserved=True,
        device='gfx1151', wave_size=32, arguments=8,
        GPU_compilation_verified=False, GPU_numerics_verified=False,
        resources_verified=False, performance_measured=False,
        production_selected=False, future_grant=False)
    return generated, proof


if __name__ == '__main__':
    import sys
    vector, body, destination = map(Path, sys.argv[1:])
    generated, proof = compose(vector.read_bytes(), body.read_bytes())
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'q8-generic-cu-declaration.inc').write_bytes(generated)
    (destination / 'q8-generic-cu-composition.json').write_text(json.dumps(proof, indent=2) + '\n')
