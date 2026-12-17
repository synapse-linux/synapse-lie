#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Observe the existing 10K benchmark. Do not edit the provider or its device code."""
import hashlib
from pathlib import Path
import sys

SOURCE = "6db9ba0bc801e7c09654f9999a4c6b2f9e055ddc95d2ccd0d0202dfbc1e2ca18"


def instrument(raw):
    if hashlib.sha256(raw).hexdigest() != SOURCE:
        raise ValueError("unrecognized 10K host")
    code = raw.decode()

    def before(anchor, lines):
        nonlocal code
        if code.count(anchor) != 1:
            raise ValueError(anchor)
        code = code.replace(anchor, lines + anchor)

    before("  Swiglu(out, s_.up_e,", """
  if (q4_sample::sample.active) {
    auto& cut = q4_sample::sample;
    if (cut.wide || gated_route != LIE_QWEN_GATED_EXPERTS_Q4_PAIR ||
        !q4_sample::copy(cut.gate, out, q4_sample::first * 640, stream_) ||
        !q4_sample::copy(cut.up, s_.up_e, q4_sample::first * 640, stream_)) return false;
    cut.pair = true;
  }
""")
    before("  if (admission.iq2_wmma) {", """
  const bool observe = iq2_scope && iq2_scope->ordinary_prefill &&
      iq2_scope->prefix_tokens == 8192 && &l == &model_->layers().front();
  auto& cut = q4_sample::sample;
  if (observe && (n_tokens != 2048 || used != 10 || c.expert_ff != 640 ||
      c.hidden_size != 2560 || c.num_experts != 512 || compact_q4_final ||
      !lie_qwen_moe_mxfp4_mixed_prefill_eligible(&host_request) ||
      dispatch.wmma_experts || dispatch.epilogue != LIE_QWEN_MOE_EPILOGUE_VEC4 ||
      !cut.start(l, x, s_.ids, mxfp4_down, stream_))) return false;
""")
    before("      if (!wide_down(route_.pair_offset, route_.pair_tiles, route_.pair_rows)", """
      if (observe && (!expert_major_pair || !route_.mixed ||
          !q4_sample::copy(cut.narrowed, x_half, q4_sample::row * 2560, stream_) ||
          !q4_sample::copy(cut.half_middle, up_half, q4_sample::first * 640, stream_))) return false;
""")
    before("      // The down projection sees one (token, slot) row per expert id.", """
      if (observe && (!cut.pair ||
          !q4_sample::copy(cut.middle, s_.gate_e, q4_sample::first * 640, stream_))) return false;
""")
    before("#if LIE_QWEN_HC_Q4_RESIDUAL_ENABLED\n  if (keep_f32_experts) return true;", """
  if (observe && !cut.finish(s_.down_e, stream_)) return false;
""")
    return b'#include "observe.hpp"\n' + code.encode()


if __name__ == "__main__":
    with Path(sys.argv[2]).open("xb") as out:
        out.write(instrument(Path(sys.argv[1]).read_bytes()))
