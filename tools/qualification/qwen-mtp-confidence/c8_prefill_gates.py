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


def fixture(root, candidate, serial=False, automatic=False, paired=False, narrow=False, down16=False):
    folder = root/"src/models/qwen38_flash_next"
    engine = folder/"engine.cpp"
    executor = folder/"kernels/rocm/executor.cpp"
    # Keep both the measured control and the opt-in recipe reproducible.
    expected = (("27f5c9f382ccfe19b09cb2efddb9b090cd863777afa05271cce489141a19fd0d",
                 "257f634697cf85557dba30c40d5b0bc17fb92089834c4335426a19f50f81d6a9")
                if candidate else
                ("b68befa9be0a4c29c583c5b5bdb50912b6a543ccbc4d2e762ac2d22e4873b239",
                 "626f74a4b186287377d0199817ecb11d635f6bbd19f9650ffe29492eb48cfa49"))
    if serial:
        expected = ("1614f5aa38ddec5649e49ae821aa921281d913b1ed08926b8a23fba3db7fcd9b",
                    "cccb7047932ec5261a349a979a8b0fe817105e9dd258419ada266adda1c07621")
    if automatic:
        check(serial and not candidate, "automatic C8 needs the shared prompt control")
        expected = ("9d4a2ec594d2317c469896d207a5c819f5e0fc4ded9bf28df2eff7c8d3f1c838", expected[1])
    if paired:
        check(automatic, "verification needs the automatic prefill control")
        expected = ("46bc6713facc72a995e858decee8b6bc62df3ff087de2c6ca0680d0cc6619252", expected[1])
    if narrow:
        check(paired, "narrow verification needs the eight-user control")
        expected = ("56c35f9526b3ce61279fadb3d5d74d40f8eb3ba1cad17a151e1793277e26297f", expected[1])
    if down16:
        check(narrow, "joined down requires the narrow verification recipe")
        expected = ("70730ba3f3aab292ba37b798ff843edda974a1e76eba8fcbe7577e5e62dad43f",
                    "2498f191b78ec646df8881414068fd3434a30a7975d55a11cde4e316cb9e99a9")
    check((sha(engine), sha(executor)) == expected,
          "different provider, inspect the composed source again")
    code = executor.read_text()
    flags = piece(engine.read_text(), "exec.lie_c1_q2_mtp_gdn_panel16 =", "exec.lie_c1_grouped_q4_verify =")
    panel = piece(code, "static const bool q2_panel_enabled =", "const bool q4_late_panel =")
    hc = piece(code, "static const char* q2_residual_override =", "if (defer_q2_residual &&")
    shared = (piece(code, "const bool share_mtp_prompt =", "const bool optimized_prompt =")
              if serial else "const bool share_mtp_prompt = mtp;")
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
struct Options {
    bool lie_c1_q2_mtp_gdn_panel16, lie_c1_q2_mtp_prefill_hc;
    bool lie_c1_q2_mtp_short_hc;
    bool lie_c8_q2_mtp_gdn_panel16, lie_c8_q2_mtp_prefill_hc;
    bool lie_q2_verify_gdn_pair, lie_q2_verify_hc_up, lie_q2_verify_gdn_narrow, lie_q2_verify_down16;
};
static Options select_options(unsigned width, unsigned capacity, unsigned chunk=2048, bool vision=false) {
    struct { unsigned decode_concurrency, max_context, lie_prefill_capacity; } options{width,capacity,chunk};
    struct { const bool* vision_; } model{&vision};
    auto* m = &model;
    Options exec{};
""" + flags + r"""
    return exec;
}
struct Gates { bool panel, hc; };
static Gates select_gates(unsigned width, unsigned capacity, unsigned start_pos, bool mtp,
                          bool prefill_phase=true, bool speculative=false, bool correction_hidden=false) {
    const Options options_ = select_options(width,capacity);
    struct {
        bool mtp_enabled_;
        unsigned max_context_;
        bool LieSteeringActive() const { return false; }
        unsigned PrefixLength() const { return 0; }
        auto VisionLayout() const { return *this; }
    } session{mtp, capacity};
    const bool share_prefill = true;
    auto LazyMtpPrefill = [] { return true; };
    auto MtpTracePosition = [] { return UINT32_MAX; };
    const unsigned n = 2048, first_layer = 0, end_layer = 48;
    struct { unsigned num_layers; } c{end_layer};
    const Layer l{{GgmlType::kIQ2_XXS}, {GgmlType::kIQ2_XXS}, {GgmlType::kQ2_K}};
""" + shared + panel + hc + r"""
    return {q2_panel, defer_q2_residual && retain_q2_residual};
}
int main(int argc, char**) {
    const bool panel_opt = argc > 1 && std::getenv("LIE_DIAG_QWEN_Q2_MTP_C8_PANEL16");
    const bool hc_opt = argc > 1 && std::getenv("LIE_DIAG_QWEN_Q2_MTP_C8_HC");
    for (unsigned w : {1u, 2u, 7u, 8u}) {
        for (unsigned capacity : {16384u, 262273u}) {
            unsigned ar_panel=0, ar_hc=0, mtp_panel=0, mtp_hc=0;
            for (unsigned i=0; i<4; ++i) {
                Gates ar = select_gates(w,capacity,2048*i,false);
                Gates mtp = select_gates(w,capacity,2048*i,true);
                assert(ar.panel && ar.hc);
                bool allowed = w==1 && capacity==262273;
                bool c8 = w==8 && capacity==16384;
                assert(mtp.panel==(allowed || (c8 && panel_opt)));
                assert(mtp.hc==((allowed && i>0) || (c8 && hc_opt)));
                if (argc > 2) {
                    for (auto v : {select_gates(w,capacity,2048*i,true,false),
                                   select_gates(w,capacity,2048*i,true,true,true),
                                   select_gates(w,capacity,2048*i,true,true,false,true)})
                        assert(!v.panel && !v.hc);
                }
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
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--candidate", action="store_true")
    version.add_argument("--serial", action="store_true")
    args = parser.parse_args()
    source = fixture(args.provider, args.candidate, args.serial)
    include = Path(__file__).resolve().parents[3]/"include"
    with tempfile.TemporaryDirectory() as temp:
        output = Path(temp)/"gates"
        flags = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"] if args.sanitize else []
        subprocess.run(["c++", "-std=c++17", "-I", str(include), *flags,
                        "-x", "c++", "-", "-o", str(output)], input=source, text=True, check=True)
        print("CPU only. Eligible full chunks out of four, Panel16 and deferred residual.", flush=True)
        for mask in range(4):
            env = {"ASAN_OPTIONS":"detect_leaks=1:halt_on_error=1", "UBSAN_OPTIONS":"halt_on_error=1"}
            for bit, suffix in enumerate(("PANEL16", "HC")):
                if mask & (1 << bit):
                    env["LIE_DIAG_QWEN_Q2_MTP_C8_"+suffix] = "1"
            print("Panel16 opt-in", bool(mask & 1), "HC opt-in", bool(mask & 2), flush=True)
            extra = ["candidate", "serial"] if args.serial else (["candidate"] if args.candidate else [])
            subprocess.run([str(output), *extra], env=env, check=True)
