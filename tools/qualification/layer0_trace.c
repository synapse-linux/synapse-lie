/* SPDX-License-Identifier: MIT */
#include "layer0_trace.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
size_t lie_qual_layer0_width(enum lie_qual_layer0_role role) {
    static const size_t widths[]={10240,10240,320,2560};
    return (unsigned)role<LIE_QUAL_L0_COUNT?widths[role]:0;
}
const char *lie_qual_layer0_filename(enum lie_qual_layer0_role role) {
    static const char *const names[]={"layer0-embedding.f32","layer0-normalized.f32",
        "layer0-low-rank.f32","layer0-mixed.f32"};
    return (unsigned)role<LIE_QUAL_L0_COUNT?names[role]:NULL;
}
bool lie_qual_layer0_init(lie_qual_layer0_trace *s,lie_qual_layer0_writer write,void *context) {
    if(!s||!write)return false;
    float *scratch=malloc(10240*sizeof(float));
    if(!scratch)return false;
    *s=(lie_qual_layer0_trace){.scratch=scratch,.write=write,.context=context};return true;
}
bool lie_qual_layer0_begin(lie_qual_layer0_trace *s) {
    if(!s||!s->scratch||s->failed)return false;
    if(s->active||s->sealed||s->rows){s->failed=true;return false;}
    s->active=true;return true;
}
bool lie_qual_layer0_add(lie_qual_layer0_trace *s,enum lie_qual_layer0_role role,
    const float *row,size_t count,uint32_t source) {
    if(!s||s->failed)return false;
    if(!s->active||s->sealed||s->busy||(unsigned)role>=LIE_QUAL_L0_COUNT||
        s->rows!=(unsigned)role||!row||!count||count!=lie_qual_layer0_width(role)) {
        s->failed=true;return false;
    }
    for(size_t i=0;i<count;++i)if(!isfinite(row[i])){s->failed=true;return false;}
    s->busy=true;bool ok=s->write(s->context,role,row,count);s->busy=false;
    if(!ok||s->failed){s->failed=true;return false;}
    s->seen[role]=true;s->source[role]=source;++s->rows;return true;
}
bool lie_qual_layer0_finish(lie_qual_layer0_trace *s) {
    if(!s||s->failed)return false;
    s->active=false;
    if(s->busy||s->sealed||s->rows!=LIE_QUAL_L0_COUNT){s->failed=true;return false;}
    s->sealed=true;return true;
}
bool lie_qual_layer0_destroy(lie_qual_layer0_trace *s) {
    if(!s)return false;
    if(s->pending||s->busy){s->failed=true;return false;}
    free(s->scratch);*s=(lie_qual_layer0_trace){0};return true;
}
