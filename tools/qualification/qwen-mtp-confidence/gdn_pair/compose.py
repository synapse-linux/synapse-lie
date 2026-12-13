#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build a synthetic two-position variant from the exact production recurrence loop."""
import hashlib
from pathlib import Path
import sys

PIN = "171dd64d99b2bda7f918843942d4dbc5361733dbd2982f8f338360fe1c124e64"


def compose(src):
    if hashlib.sha256(src).hexdigest() != PIN:
        raise ValueError("unreviewed recurrence source")
    text = src.decode()
    body = text[text.index("template<bool kBatch>\n__global__ void GdnKernel"):
                text.index("\n#if", text.index("__global__ void GdnKernel"))]
    body = body.replace("void GdnKernel(", "void DeferredPairKernel(")
    # After an acceptance the next launch consumes the previous update.
    # All row groups read it, so the new update must use another address.
    replay = text[text.index("    const float key = update["):text.index("\n  }\n  state[i] = value;")]
    before = """  static_assert(kBatch);
  if (const float* update = batch[blockIdx.z].state_snapshots.rows[1]) {
#pragma unroll
    for (unsigned i = 0; i < slice; ++i) {
      const auto k = i0 + i;
      float value = row[i];
""" + replay + """
      row[i] = value;
    }
  }
"""
    hook = "  const float q_scale"
    body = body.replace(hook, before+hook)
    start = body.index("    if ((kBatch ? batch[blockIdx.z].state_snapshots")
    compact = body[body.index("        if (j == 0 && h < k_heads)", start):
                   body.index("\n      }\n    }\n  }\n#pragma unroll", start)]
    result = body[:start]+"""    if (t == 0) {
#pragma unroll
      for (unsigned i = 0; i < slice; ++i)
        S[i] = row[i];
    } else {
      float* snap = batch[blockIdx.z].state_snapshots.rows[0];
""" + compact + """
    }
  }
}
"""
    if result.count("float value = row[i]") != 1 or result.count("GdnLastUpdate(") != 2:
        raise ValueError("missing update")
    return ("// SPDX-License-Identifier: MIT\n// Copyright (c) 2026 Gufo contributors, Synapse adaptations.\n"
            "namespace lie::qwen_hip::recurrent {\n"+result+"}\n")


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(compose(Path(sys.argv[1]).read_bytes()))
