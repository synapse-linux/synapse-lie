#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compile the measured provider's C8 eligibility expressions in a CPU fixture."""
import argparse
from pathlib import Path
import subprocess
import tempfile

from report import check, sha


def piece(source, begin, end):
    check(source.count(begin) == 1, "ambiguous selector: "+begin)
    start = source.index(begin)
    return source[start:source.index(end, start)]


def fixture(root):
    folder = root/"src/models/qwen38_flash_next"
    engine = folder/"engine.cpp"
    executor = folder/"kernels/rocm/executor.cpp"
    # Compile only the pinned expressions of the measured B build.
    check(sha(engine) == "b68befa9be0a4c29c583c5b5bdb50912b6a543ccbc4d2e762ac2d22e4873b239" and
          sha(executor) == "626f74a4b186287377d0199817ecb11d635f6bbd19f9650ffe29492eb48cfa49",
          "different provider, inspect the composed source again")
    code = executor.read_text()
    flags = piece(engine.read_text(), "exec.lie_c1_q2_mtp_gdn_panel16 =", "exec.lie_c1_grouped_q4_verify =")
    panel = piece(code, "static const bool q2_panel_enabled =", "const bool q4_late_panel =")
    hc = piece(code, "static const char* q2_residual_override =", "if (defer_q2_residual &&")
    # Positive prerequisites for an eligible unobserved, full Q2 text chunk.
    # This deliberately ends before shape, tensor binding and launch validation.
    return r"""
#include <cassert>
#include <initializer_list>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "lie/qwen_hc_moe_next.h"
namespace lie_gufo { static void* activation_observer = nullptr; }
enum class GgmlType { kIQ2_XXS, kQ2_K };
struct Tensor { GgmlType type; };
struct Layer { Tensor ffn_gate_exps, ffn_up_exps, ffn_down_exps; };
struct Options { bool lie_c1_q2_mtp_gdn_panel16, lie_c1_q2_mtp_prefill_hc; };
struct Gates { bool panel, hc; };
static Gates select_gates(unsigned width, unsigned capacity, unsigned start_pos, bool mtp) {
    struct { unsigned decode_concurrency; } options{width};
    Options exec{};
""" + flags + r"""
    const Options& options_ = exec;
    struct { bool mtp_enabled_; unsigned max_context_; } session{mtp, capacity};
    const bool share_mtp_prompt = mtp, speculative = false, correction_hidden = false;
    const unsigned n = 2048, first_layer = 0, end_layer = 48;
    struct { unsigned num_layers; } c{end_layer};
    const Layer l{{GgmlType::kIQ2_XXS}, {GgmlType::kIQ2_XXS}, {GgmlType::kQ2_K}};
""" + panel + hc + r"""
    return {q2_panel, defer_q2_residual && retain_q2_residual};
}
int main() {
    for (unsigned w : {1u, 8u}) {
        for (unsigned capacity : {16384u, 262273u}) {
            unsigned ar_panel=0, ar_hc=0, mtp_panel=0, mtp_hc=0;
            for (unsigned i=0; i<4; ++i) {
                Gates ar = select_gates(w,capacity,2048*i,false);
                Gates mtp = select_gates(w,capacity,2048*i,true);
                assert(ar.panel && ar.hc);
                bool allowed = w==1 && capacity==262273;
                assert(mtp.panel==allowed && mtp.hc==(allowed && i>0));
                ar_panel+=ar.panel; ar_hc+=ar.hc;
                mtp_panel+=mtp.panel; mtp_hc+=mtp.hc;
            }
            std::printf("width=%u capacity=%u AR=%u,%u MTP=%u,%u\n",
                        w,capacity,ar_panel,ar_hc,mtp_panel,mtp_hc);
        }
    }
}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", type=Path)
    parser.add_argument("--sanitize", action="store_true")
    args = parser.parse_args()
    source = fixture(args.provider)
    include = Path(__file__).resolve().parents[3]/"include"
    with tempfile.TemporaryDirectory() as temp:
        output = Path(temp)/"gates"
        flags = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"] if args.sanitize else []
        subprocess.run(["c++", "-std=c++17", "-I", str(include), *flags,
                        "-x", "c++", "-", "-o", str(output)], input=source, text=True, check=True)
        print("CPU only. Eligible full chunks out of four, Panel16 and deferred residual.", flush=True)
        subprocess.run([str(output)], env={"ASAN_OPTIONS":"detect_leaks=1:halt_on_error=1",
                                         "UBSAN_OPTIONS":"halt_on_error=1"}, check=True)
