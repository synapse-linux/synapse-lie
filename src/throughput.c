/* SPDX-License-Identifier: MIT */
#include "throughput.h"
static bool add(uint64_t *value,uint64_t delta) {
    if(delta>UINT64_MAX-*value){*value=UINT64_MAX;return false;}
    *value+=delta;return true;
}
void lie_throughput_info_init(lie_throughput_info *out) {
    if(out)*out=(lie_throughput_info){.abi_version=LIE_THROUGHPUT_ABI,
        .struct_bytes=sizeof(*out),.prefill.valid=true,.decode.valid=true,
        .cache_count_valid=true};
}
void lie_throughput_record(lie_phase_throughput *p,uint64_t tokens,
                          uint64_t ns,bool clock_valid,bool failed) {
    lie_throughput_record_many(p,1,tokens,ns,clock_valid,failed?1:0);
}
void lie_throughput_record_many(lie_phase_throughput *p,uint64_t calls,uint64_t tokens,
                                uint64_t ns,bool clock_valid,uint64_t failures) {
    if(p->chunk_ns>=UINT64_C(1000000000))
        p->chunk_calls=p->chunk_tokens=p->chunk_ns=0;
    p->valid&=add(&p->calls,calls);
    p->valid&=add(&p->tokens,tokens);
    p->valid&=add(&p->chunk_calls,calls);
    p->valid&=add(&p->chunk_tokens,tokens);
    if(clock_valid){
        p->valid&=add(&p->duration_ns,ns);
        p->valid&=add(&p->chunk_ns,ns);
    }else p->valid=false;
    if(failures){p->valid&=add(&p->failed_calls,failures);p->valid=false;}
}
void lie_throughput_cache(lie_throughput_info *p,uint64_t tokens) {
    p->cache_count_valid&=add(&p->cached_tokens,tokens);
}
bool lie_throughput_rate(const lie_phase_throughput *p,bool chunk,double *out) {
    if(!p||!out||!p->valid||p->active)return false;
    uint64_t ns=chunk?p->chunk_ns:p->duration_ns;
    if(!ns||!(chunk?p->chunk_calls:p->calls))return false;
    *out=(double)(chunk?p->chunk_tokens:p->tokens)*1e9/(double)ns;return true;
}
