#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate a diagnostic driver from the cold driver without editing the benchmark.

The production sample, job emission and core code stay intact. Ordinary
repetitions have identical prompts and could only establish full hits.
Use separate witnesses to prime RAM at 6144, then submit the full cohort.
"""
from hashlib import sha256
from pathlib import Path

ARCHIVED_SOURCE = "5b89ccb9c7fa5dd9495d6aea0ebb5a983f49b41466480488937013eed36c0934"
# a837bf91b added stdout output without changing the diagnostic caller.
SOURCES = frozenset({
    ARCHIVED_SOURCE,
    "0f4a7a8d95fc2cf282e07ae83184e4528cb092a2e08108fe70998b8003046869",
})
LOOP = """    }else for(unsigned rep=0;rep<warmups+repetitions;++rep)
        if(!sample_impl(core,&request,users,chat_owned&&chat.choices>1,rep,rep<warmups,timeout,
                        progress_ms,plan_path?&plan:NULL,w,NULL,f,error,NULL,report_output_drift,cohort_stride))goto done;"""

PRIME = r"""    }else{
        if(request.kind!=LIE_INPUT_TOKENS || request.token_count!=8192 ||
           users!=8 || context!=16384 || cohort_stride!=8192 || chunk!=2048 ||
           tg!=128 || warmups || repetitions!=1 || plan_path || chat_owned ||
           live_session_cache || ssd.directory || cache_bytes!=LIE_CACHE_RAM_AUTO ||
           !policy.enabled || schedule!=LIE_SCHEDULE_COLD_EXCLUSIVE){
            snprintf(error,sizeof(error),"Wrong G01 RAM diagnostic configuration");
            goto done;
        }
        lie_core_request seed=request;
        seed.token_count=6144;
        seed.max_tokens=1;
        witness prefixes[LIE_CORE_JOBS]={0};
        fputs("G01_RAM seed 8 6144 1\n",stderr);
        bool primed=sample_impl(core,&seed,users,false,0,true,timeout,0,NULL,prefixes,NULL,
                                f,error,NULL,false,cohort_stride);
        for(unsigned i=0;i<users;++i){
            free(prefixes[i].prompt);
            free(prefixes[i].output);
        }
        if(!primed)goto done;
        fputs("G01_RAM replay 8 8192 128\n",stderr);
        if(!sample_impl(core,&request,users,false,1,false,timeout,0,NULL,w,NULL,
                        f,error,NULL,false,cohort_stride))goto done;
    }"""


def driver(source):
    if sha256(source).hexdigest() not in SOURCES or source.count(LOOP.encode()) != 1:
        raise ValueError("Requalify the core driver before changing its diagnostic loop")
    return source.replace(LOOP.encode(), PRIME.encode())


def archived_source(generated, loop=PRIME.encode()):
    """Recover the exact pinned source from a sealed historical driver."""
    if generated.count(loop) != 1:
        raise ValueError("Missing or repeated archived diagnostic loop")
    source = generated.replace(loop, LOOP.encode(), 1)
    if sha256(source).hexdigest() != ARCHIVED_SOURCE:
        raise ValueError("Archived core driver source changed")
    return source


if __name__ == "__main__":
    print(driver((Path(__file__).resolve().parents[2]/"core-bench.c").read_bytes()).decode(), end="")
