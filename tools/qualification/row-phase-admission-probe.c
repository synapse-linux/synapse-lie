/* SPDX-License-Identifier: MIT */
/* Cold-only original-table selector; core C17 owns policy and all lifetimes. */
#define _POSIX_C_SOURCE 200809L
#include "row-phase-admission-probe.h"
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool eligible(const lie_row_reader_options *o) {
    return o && o->abi_version==LIE_ROW_READER_ABI && o->struct_bytes==sizeof(*o) &&
        o->encoding==LIE_WEIGHT_ENCODING_BF16 && o->elements==160 &&
        o->rows==LIE_ROW_PHASE_ADMISSION_ROWS && o->io==LIE_ROW_BUFFERED &&
        !o->readers && o->requests==3 && o->max_rows>=32768 &&
        o->cache_bytes==(size_t)8*1024*1024 &&
        o->max_owned_bytes==(size_t)64*1024*1024;
}
lie_row_status lie_row_phase_admission_choose(const lie_row_reader_options *o,
    const char *value,lie_row_phase_admission_policy *policy,bool *enabled) {
    if(!o || !policy || !enabled) return LIE_ROW_INVALID;
    bool selected=false;
    if(eligible(o) && value) {
        if(strcmp(value,"0") && strcmp(value,"1"))return LIE_ROW_INVALID;
        selected=!strcmp(value,"1");
    }
    *policy=selected?(lie_row_phase_admission_policy){32768,LIE_ROW_PHASE_ADMISSION_CUT}
                    :(lie_row_phase_admission_policy){0};
    *enabled=selected;return LIE_ROW_OK;
}
lie_row_status __real_lie_row_reader_create(const lie_row_reader_options *,lie_row_reader **);
lie_row_status __real_lie_row_reader_close(lie_row_reader **,int *);
lie_row_status __wrap_lie_row_reader_create(const lie_row_reader_options *o,lie_row_reader **out) {
    if(!eligible(o) || !out)return __real_lie_row_reader_create(o,out);
    lie_row_phase_admission_policy selected;bool enabled;
    lie_row_status rc=lie_row_phase_admission_choose(o,getenv(LIE_ROW_PHASE_ADMISSION_ENV),&selected,&enabled);
    if(rc!=LIE_ROW_OK)return rc;
    rc=__real_lie_row_reader_create(o,out);
    if(rc==LIE_ROW_OK && enabled) {
        rc=lie_row_reader_phase_admission_configure(*out,&selected);
        if(rc!=LIE_ROW_OK) {
            lie_row_status retired=__real_lie_row_reader_close(out,NULL);
            if(retired!=LIE_ROW_OK)rc=retired; /* Preserve an unjoined partial owner. */
        }
    }
    int saved=errno;lie_row_reader_info i={0};lie_row_phase_admission_info a={0};
    bool described=rc==LIE_ROW_OK && lie_row_reader_describe(*out,&i)==LIE_ROW_OK &&
        lie_row_reader_phase_admission_describe(*out,&a)==LIE_ROW_OK;
    fprintf(stderr,"LIE_ROW_PHASE_CREATE {\"enabled\":%s,\"status\":%u,"
        "\"described\":%s,\"row_end\":%"PRIu64",\"request_rows\":%zu,"
        "\"row_bytes\":%zu,\"readers\":%u,\"direct\":%s,\"owned_bytes\":%zu}\n",
        enabled?"true":"false",(unsigned)rc,described?"true":"false",
        a.policy.row_end,a.policy.request_rows,i.row_bytes,i.readers,
        i.direct?"true":"false",i.owned_bytes);
    errno=saved;return rc;
}
lie_row_status __wrap_lie_row_reader_close(lie_row_reader **owner,int *detail) {
    int entry=errno;lie_row_reader_info i={0};lie_row_phase_admission_info a={0};
    bool described=owner && *owner && lie_row_reader_describe(*owner,&i)==LIE_ROW_OK &&
        lie_row_reader_phase_admission_describe(*owner,&a)==LIE_ROW_OK;
    errno=entry;lie_row_status rc=__real_lie_row_reader_close(owner,detail);int saved=errno;
    if(described)fprintf(stderr,"LIE_ROW_PHASE_CLOSE {\"enabled\":%s,\"status\":%u,"
        "\"active\":%u,\"ready\":%u,\"output_bytes\":%zu,\"owned_bytes\":%zu,"
        "\"peak_owned_bytes\":%zu,\"published_rows\":%"PRIu64",\"bypassed_rows\":%"PRIu64","
        "\"unique_rows\":%"PRIu64",\"cache_hits\":%"PRIu64",\"read_calls\":%"PRIu64","
        "\"read_bytes\":%"PRIu64",\"cancelled\":%"PRIu64",\"io_failures\":%"PRIu64"}\n",
        a.enabled?"true":"false",(unsigned)rc,i.active,i.ready,i.output_bytes,i.owned_bytes,
        i.peak_owned_bytes,a.published_rows,a.bypassed_rows,i.unique_rows,i.cache_hits,
        i.read_calls,i.read_bytes,i.cancelled,i.io_failures);
    errno=saved;return rc;
}
