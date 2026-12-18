# SPDX-License-Identifier: MIT
"""Compose the retained C1 state reader with the private, per-chunk observers."""
from pathlib import Path


def source():
    here = Path(__file__).parent
    capture = (here / "c1_hc_witness.c").read_text()
    for old, new in (
        ("layout.context_tokens != 4096",
         "(layout.context_tokens != 4096 && layout.context_tokens != 262273)"),
        ("active || tokens != 2048", "active || !tokens || tokens > 2048"),
        ("    active = NULL;\n    if (status != LIE_OK) return status;",
         '    active = NULL;\n    fprintf(stderr, "G01_CHUNK %zu %d\\n", tokens, (int)status);\n'
         '    if (status != LIE_OK || tokens != 2048) return status;'),
    ):
        if capture.count(old) != 1:
            raise ValueError(f"C1 witness changed at {old}")
        capture = capture.replace(old, new)
    return capture + (here / "c1_decode_seam_hooks.c").read_text()


if __name__ == "__main__":
    print(source(), end="")
