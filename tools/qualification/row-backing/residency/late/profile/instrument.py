#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Observe the actual Q4 selector and successful host calls in a private walk."""
import hashlib
from pathlib import Path
import sys

SWITCH = "G01_Q4_PROFILE_20K"
SOURCE = "b729636c0321776405504296ead9ed1a2ca2782c1081e2702f353bb584c8f3d0"


def generate(raw):
    if hashlib.sha256(raw).hexdigest() != SOURCE:
        raise ValueError("unrecognized context-control source")
    code = raw.decode()

    def edit(anchor, replacement):
        nonlocal code
        if code.count(anchor) != 1:
            raise ValueError(anchor)
        code = code.replace(anchor, replacement)

    anchor = "  bool automatic_q4_profile = false;"
    edit(anchor, anchor + f'''
  static const bool extended = lie_kernel_variant_enabled(false, std::getenv("{SWITCH}"));
  if (ordinary_prompt && n == 2048) g01_route = {{}};''')
    edit("lie_qwen_q4_prefill_qualified_chunk(start_pos, n, session.max_context_)",
         "g01_q4_profile_chunk(start_pos, n, session.max_context_, extended)")
    for anchor, counter in (
        ('''      AssignError(error_msg, "packed GDN and SSM output failed");
      return false;
    }''', "panel"),
        ("        publish_half();\n        q4_residual->pending = false;", "hc"),
        ('''        AssignError(error_msg, "routed MXFP4 down GEMM failed");
        return false;
      }''', "down"),
        ("      // Only the retained row will consume the otherwise partial F32 output.", "last"),
    ):
        edit(anchor, anchor + "\n      ++g01_route." + counter + ";")
    # Keep the late panel, HC and speculative verification conditions untouched.
    anchor = '''             "hidden keep", error_msg)) {
    return false;
  }'''
    edit(anchor, anchor + r'''
  if (ordinary_prompt && n == 2048)
    std::fprintf(stderr, "G01_PROFILE [%zu,%u,%u,%u,%u,%u,%u,%u,%u]\n",
                 static_cast<std::size_t>(start_pos), static_cast<unsigned>(session.mtp_enabled_),
                 static_cast<unsigned>(share_mtp_prompt), static_cast<unsigned>(automatic_q4_profile),
                 g01_profile_mask(q4_profile), g01_route.panel, g01_route.hc,
                 g01_route.down, g01_route.last);''')
    return (b'#include "chunk.h"\n'
            b'static thread_local struct { unsigned panel, hc, down, last; } g01_route;\n'
            + code.encode())


if __name__ == "__main__":
    src, dest = map(Path, sys.argv[1:])
    data = generate(src.read_bytes())
    with dest.open("xb") as f:
        f.write(data)
