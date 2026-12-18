#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compile the adapter's actual MTP checkpoint suffix with a CPU runtime stub."""
import argparse
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]


def fixture(halo=True):
    source = (ROOT / "adapters/gufo.cpp").read_text()
    start = source.index("        if(m->runtime->drafts){", source.index("char device[1024]"))
    end = source.index("            if(length<0||static_cast<size_t>(length)>=sizeof(mtp_policy))", start)
    # The format and size must match the real buffer for overflow checks.
    if "mtp_policy[192]={}" not in source[source.index("char device[1024]"):start]:
        raise ValueError("update the fixture for the new policy buffer")
    return f"#define LIE_QWEN_HALO_PROMPT {int(halo)}\n" + r"""
#include <cassert>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>
#include <set>
#include "lie/kernel_plan.h"
#include "lie/prefill.h"
#include "lie/qwen_hc_moe_next.h"
#define LIE_HIP_ARCHITECTURE arch
#define LIE_QWEN_Q2_OPTIMIZED 1
struct Context {
    unsigned capacity;
    unsigned MaxContext() const { return capacity; }
};
static const Context native{16384};
struct Runtime {
    unsigned chunk, width, drafts, state_quant;
    const Context *model=&native;
    bool vision_admitted=false;
};
struct Model { Runtime *runtime; };
static std::string policy(Runtime r, const char *arch) {
    Model model{&r};
    Model *m=&model;
    char mtp_policy[192]={};
""" + source[start:end] + r"""
            assert(length>0&&static_cast<size_t>(length)<sizeof(mtp_policy));
        }
    return mtp_policy;
}

static void flag(const char *name, bool value) {
    assert(!setenv(name,value?"1":"0",1));
}

int main() {
    unsigned cases=0;
    for (auto chunk : {2048u,4096u,8192u,32768u,1024u}) {
      for (auto width : {1u,2u,7u,8u}) {
        for (auto q : {2u,4u}) {
          for (auto arch : {"gfx1151","gfx1150"}) {
            std::set<std::string> policies;
            for (unsigned mask=0; mask<64; ++mask) {
                flag("LIE_DIAG_QWEN_Q2_MTP_SHORT_HC",mask&8);
                flag("LIE_DIAG_QWEN_Q2_MTP_GDN_PANEL16",mask&1);
                flag("LIE_DIAG_QWEN_Q2_MTP_PREFILL_HC",mask&2);
                flag("LIE_DIAG_QWEN_Q2_MTP_C8_PANEL16",mask&1);
                flag("LIE_DIAG_QWEN_Q2_MTP_C8_HC",mask&2);
                flag("LIE_DIAG_QWEN_MTP_TARGET_PREFILL",!(mask&4));
                flag("LIE_DIAG_QWEN_Q2_MTP_12K_PANEL16",mask&16);
                flag("LIE_DIAG_QWEN_Q2_MTP_12K_HC",mask&32);
                auto text=policy({chunk,width,2,q},arch);
                if (mask&8) {
                    assert(!unsetenv("LIE_DIAG_QWEN_Q2_MTP_SHORT_HC"));
                    assert(text==policy({chunk,width,2,q},arch));
                }
                assert(policy({chunk,width,0,q},arch).empty());
                auto has=[&](const char *marker){return text.find(marker)!=std::string::npos;};
                const bool separate = !LIE_QWEN_HALO_PROMPT && chunk >= 2048;
                assert(has("/target-2k-off-v1") == (separate && (mask&4)));
                assert(has("/target-2k-on-v1") == (separate && !(mask&4)));
                assert(has("/mode=mtp/drafts=2/predictor-history-v1"));
                assert(text != policy({chunk,width,1,q},arch));
                const Context cap{262273};
                Runtime trial{chunk,width,2,q,&cap};
                flag(LIE_QWEN_Q2_32K_ENV,true);
                flag(LIE_QWEN_Q2_FIRST_ENV,true);
                assert(policy(trial,arch)==text);
                trial.vision_admitted=true;
                assert(policy(trial,arch)==text);
                flag("LIE_DIAG_QWEN_Q2_C8_RESUME",true);
                assert((policy(trial,arch)!=text)==(q==2 && width==8 && !strcmp(arch,"gfx1151")));
                flag("LIE_DIAG_QWEN_Q2_C8_RESUME",false);
                flag("LIE_DIAG_QWEN_MTP_C1_Q4_ROUTED",false);
                assert(policy(trial,arch)!=text);
                flag("LIE_DIAG_QWEN_MTP_C1_Q4_ROUTED",true);
                assert(!unsetenv(LIE_QWEN_Q2_FIRST_ENV));
                assert(!unsetenv(LIE_QWEN_Q2_32K_ENV));
                policies.insert(text);
                ++cases;
            }
            assert(policies.size()==((!LIE_QWEN_HALO_PROMPT && chunk>=2048)?2:1));
          }
        }
      }
    }
    printf("PASS %u AR and %u MTP suffixes, CPU only.\n",cases,cases);
}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sanitize", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work) / "fixture"
        cmd = ["c++", "-std=c++17", "-Wall", "-Werror", "-Iinclude", "-x", "c++", "-", "-o", exe]
        if args.sanitize:
            cmd.extend(["-fsanitize=address,undefined", "-fno-omit-frame-pointer"])
        for halo in (True, False):
            subprocess.run(cmd, input=fixture(halo), text=True, cwd=ROOT, check=True)
            env = dict(ASAN_OPTIONS="detect_leaks=1:halt_on_error=1", UBSAN_OPTIONS="halt_on_error=1")
            subprocess.run([exe], env=env, check=True)
