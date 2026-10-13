#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Counterexamples for the source-fidelity gate, not numerical GPU tests."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "third_party/tensorfold-v061-path/src/tensorfold/cuda/kernels/gdn.cu"
NATIVE = "kernels/cuda/gdn_tree.cu"


def main():
    originals = {path: (ROOT / path).read_text() for path in (SOURCE, NATIVE, "CMakeLists.txt")}
    cases = [(None, None, None),
        (NATIVE, "head % hk", "head / (hv / hk)"),
        (NATIVE, "mem = mem + s[i] * k[i];", "mem = fmaf(s[i], k[i], mem);"),
        (NATIVE, "if constexpr (GUARDED) { if (*guard) return; }", "if (*guard) return;"),
        (NATIVE, "if (a->slots <= 8) return TREE(8, 2, 4, false);", "if (a->slots <= 7) return TREE(8, 2, 4, false);"),
        (NATIVE, "replay_kernel<QK, 8, 4, GUARDED>", "replay_kernel<QK, 4, 4, GUARDED>"),
        (SOURCE, "constexpr int DK = 128;", "constexpr int DK = 64;"),
        ("CMakeLists.txt", "target_compile_options(lie_cuda_gdn_tree PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3;--fmad=false>)",
         "target_compile_options(lie_cuda_gdn_tree PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3;--fmad=true>)")]
    with tempfile.TemporaryDirectory(prefix="lie-gdn-source-") as directory:
        private = Path(directory)
        for index, (path, old, new) in enumerate(cases):
            for name, text in originals.items():
                if name == path:
                    assert old in text
                    text = text.replace(old, new, 1)
                dest = private / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(text)
            r = subprocess.run([sys.executable, "-B", str(ROOT / "tools/import-gdn-tree-kernels.py"),
                                "--root", str(private)], text=True, capture_output=True, timeout=10)
            if index:
                assert r.returncode != 0, (index, r.stdout, r.stderr)
            else:
                assert r.returncode == 0, (r.stdout, r.stderr)
                receipt = json.loads(r.stdout)
                assert receipt["complete_body_equal_after_documented_adaptations"]
                assert receipt["dispatch_verified_against_original"]
                assert receipt["separate_operation_rounding_flags_verified"]
                assert not receipt["gpu_run"] and not receipt["numerical_qualified"]
    print(json.dumps({"exit_code": 0, "accepted_control": 1, "refused_mutations": 7,
                      "scope": "Source-fidelity counterexamples only; no GPU numerical evidence"}))


if __name__ == "__main__":
    main()
