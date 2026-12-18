# SPDX-License-Identifier: MIT
"""Generate a private host-only crossover on the pinned Q4 executor."""
import hashlib
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXPERTS = HERE.parents[3] / "experts"
SOURCE = "414d330d68c48fe94d96e3fde325016923bc2a506879ddedea7fa5297b01c829"


def once(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise ValueError(f"unmatched projection anchor {anchor!r}")
    return text.replace(anchor, replacement)


def generate(raw):
    if hashlib.sha256(raw).hexdigest() != SOURCE:
        raise ValueError("unrecognized Q4 C1 host")
    # Keep the same native binary row format as the 10K arithmetic control.
    spec = importlib.util.spec_from_file_location("sample_row", EXPERTS / "inject.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    probe.SOURCE = SOURCE
    source = probe.instrument(raw).decode()
    header = (EXPERTS / "observe.hpp").read_text()
    header = once(header, 'wide ? "trial.bin" : "base.bin"', 'sample_path(wide)')
    header = once(header, "struct Row {", (HERE / "factor.inc").read_text() + "\nstruct Row {")
    source = once(source, "  const bool observe = iq2_scope &&", """
  const bool late = iq2_scope && iq2_scope->ordinary_prefill && iq2_scope->prefix_tokens >= 8192;
  const auto arm = q4_sample::arm();
  const bool gate_only = late && arm == q4_sample::Gate;
  const bool down_only = late && arm == q4_sample::Down;
  const bool half_gate = mxfp4_down && !down_only;
  if (late && (arm == q4_sample::Invalid || n_tokens != 2048 || used != 10 ||
      c.expert_ff != 640 || c.hidden_size != 2560 || c.num_experts != 512 ||
      compact_q4_final || keep_f32_experts || dispatch.wmma_experts ||
      mxfp4_down != (arm != q4_sample::Base) ||
      dispatch.epilogue != LIE_QWEN_MOE_EPILOGUE_VEC4)) return false;
  const bool observe = iq2_scope &&""")
    source = once(source, "cut.start(l, x, s_.ids, mxfp4_down, stream_)",
                  "cut.start(l, x, s_.ids, half_gate, stream_)")
    source = once(source, "    const bool gated_ok = expert_major_pair", """
    const bool gated_ok = down_only
        ? GatedExperts(l.ffn_gate_exps, l.ffn_up_exps, x, s_.ids, s_.gate_e,
                       n_tokens, used, error_msg, nullptr)
        : expert_major_pair""")
    source = once(source, "      if (observe && (!expert_major_pair", """
      if (down_only) {
        if (observe && (!cut.pair ||
            !q4_sample::copy(cut.middle, s_.gate_e, q4_sample::first * 640, stream_))) return false;
        NarrowActivations(s_.gate_e, up_half, false,
                          static_cast<std::size_t>(slots) * c.expert_ff, stream_);
      }
      if (observe && !down_only && (!expert_major_pair""")
    source = once(source, "      if (!wide_down(route_.pair_offset,", """
      if (gate_only) {
        WidenHalf(up_half, s_.gate_e, static_cast<std::size_t>(slots) * c.expert_ff, stream_);
        if (!Experts(l.ffn_down_exps, s_.gate_e, s_.ids, s_.down_e, slots, 1,
                     n_tokens, error_msg)) return false;
      } else if (!wide_down(route_.pair_offset,""")
    source = once(source, "  if (observe && !cut.finish", """
  if (late)
    std::fprintf(stderr, "G01_PATH [%u,%u,%d,%d,%d]\\n", unsigned(iq2_scope->prefix_tokens),
        unsigned(&l - &model_->layers().front()), int(half_gate), int(mxfp4_down && !gate_only),
        int(half_gate && expert_major_pair && route_.mixed));
  if (observe && !q4_sample::chunk(x, s_.ids, s_.weights,
        half_gate ? s_.up_e : s_.gate_e, half_gate, s_.down_e, stream_)) return false;
  if (observe && !cut.finish""")
    return header, source


if __name__ == "__main__":
    host, directory = map(Path, sys.argv[1:])
    for name, content in zip(("observe.hpp", "executor.cpp"), generate(host.read_bytes()), strict=True):
        with (directory / name).open("x") as out:
            out.write(content)
