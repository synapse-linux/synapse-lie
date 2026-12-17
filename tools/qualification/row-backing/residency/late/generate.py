#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Instrument a private copy of the exact 20K host binding. No device edits."""
import hashlib
from pathlib import Path
import sys

SOURCE = "b729636c0321776405504296ead9ed1a2ca2782c1081e2702f353bb584c8f3d0"
PANEL = "G01_Q4_LATE_GDN"
HC = "G01_Q4_LATE_HC"


def generate(raw):
    if hashlib.sha256(raw).hexdigest() != SOURCE:
        raise ValueError("unrecognized 20K control")
    code = raw.decode()

    def edit(anchor, replacement):
        nonlocal code
        if code.count(anchor) != 1:
            raise ValueError(anchor)
        code = code.replace(anchor, replacement)

    anchor = "  const bool optimized_prompt = prefill_phase && !speculative &&"
    edit(anchor, f'''  const bool late_probe = g01_late_prompt(options_.lie_c1_q4_prefill_profile,
      share_mtp_prompt, session.max_context_, start_pos, n);
  static const bool late_gdn_probe = lie_kernel_variant_enabled(false, std::getenv("{PANEL}"));
  static const bool late_hc_probe = lie_kernel_variant_enabled(false, std::getenv("{HC}"));
  if (share_mtp_prompt) g01_gdn = g01_hc = 0;
''' + anchor)
    for prefix, switch in (
        ("const bool q4_late_panel = late_panel_position && start_pos < q4_panel_limit &&\n        ", "late_gdn_probe"),
        ("const bool late_residual = late_residual_enabled && ", "late_hc_probe"),
    ):
        edit(prefix + "!session.mtp_enabled_ &&",
             prefix + f"(!session.mtp_enabled_ || (late_probe && {switch})) &&")

    # Count successful dispatches. A failed layer or a failed hidden copy
    # cannot publish a complete sample. Keep stderr out of the layer loop.
    anchor = '''      AssignError(error_msg, "packed GDN and SSM output failed");
      return false;
    }'''
    edit(anchor, anchor + "\n    ++g01_gdn;")
    anchor = "        publish_half();\n        q4_residual->pending = false;"
    edit(anchor, anchor + "\n        ++g01_hc;")
    anchor = '''             "hidden keep", error_msg)) {
    return false;
  }'''
    edit(anchor, anchor + r'''
  if (share_mtp_prompt)
    std::fprintf(stderr, "G01_LATE [%zu,%u,%u,%u]\n",
                 static_cast<std::size_t>(start_pos), static_cast<unsigned>(late_probe),
                 g01_gdn, g01_hc);''')
    return (b'#include "selection.h"\nstatic thread_local unsigned g01_gdn, g01_hc;\n'
            + code.encode())


if __name__ == "__main__":
    src, dest = map(Path, sys.argv[1:])
    data = generate(src.read_bytes())
    with dest.open("xb") as f:
        f.write(data)
