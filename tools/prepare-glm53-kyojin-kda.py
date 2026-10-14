#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Select a pinned numerical body from the independently fetched Kyojin source.

No network, build, dependency installation or model access. Existing selected
files must match exactly; the tool never overwrites an altered destination.
"""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    manifest = json.loads((root / "config/glm53-kda-chunk-port.json").read_text())
    original = (args.source / manifest["source"]).read_bytes()
    assert hashlib.sha256(original).hexdigest() == manifest["original_sha256"]
    body = original.decode()
    for old, new in [
        ('extern "C" __global__', '__global__'),
        ('const float* __restrict__ h0', 'const float* h0'),
        ('float* __restrict__ ht', 'float* ht'),
    ]:
        assert body.count(old) == 1, old
        body = body.replace(old, new)
    prefix = (
        "/* SPDX-License-Identifier: MIT\n"
        " * Copyright (c) 2025 Turboderp\n"
        " * Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li\n"
        " * Selected Kyojin HIP numerical body at9b43d671. See THIRD_PARTY_GLM.md.\n"
        " */\n"
    )
    files = {
        "kda-fused.inc": (prefix + body).encode(),
        "LICENSE": (args.source / "LICENSE").read_bytes(),
        "LICENSE-fla": (args.source / "exllamav3/vendor/fla/LICENSE").read_bytes(),
    }
    for name, source in manifest.get("additional_sources", {}).items():
        assert name == "kda-inter-off.inc"
        data = (args.source / source["source"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == source["original_sha256"]
        text = data.decode()
        body = text[text.index("#define BT 64"):text.index("\nvoid kda_inter_off(const at::Tensor& q")]
        files[name] = (
            "/* SPDX-License-Identifier: MIT\n"
            " * Copyright (c) 2025 Turboderp\n"
            " * Selected Kyojin numerical body at9b43d671; no Torch binding.\n"
            " */\n" + body +
            "\n#undef BT\n#undef KD\n#undef NTH\n#undef KC\n#undef LDP\n#undef NSC\n"
        ).encode()
    destination = root / manifest["directory"]
    for name, data in files.items():
        assert hashlib.sha256(data).hexdigest() == manifest["files"][name], name
        if (destination / name).exists():
            assert (destination / name).read_bytes() == data, name
    destination.mkdir(exist_ok=True)
    for name, data in files.items():
        path = destination / name
        if not path.exists():
            with path.open("xb") as out:
                out.write(data)
    print(json.dumps({"pin": manifest["pin"], "verified_files": len(files),
                      "GPU_started": False, "dependencies_installed": False}))


if __name__ == "__main__":
    main()
