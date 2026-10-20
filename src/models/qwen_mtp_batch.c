/* SPDX-License-Identifier: MIT */
/* Original Gufo Flash-Next MTP physical-batch cost table and decision policy,
 * pin f783fedb9bea2ec7de941f6da4e02f4a4596b29e. Arithmetic and observed
 * sample order are retained. CPU policy only; no numerical GPU operation. */
#include "lie/qwen_mtp_batch.h"
#include "qwen_mtp_costs_internal.h"
#include <math.h>
#include <stdbool.h>

static const float cycle_ms[3][5][8] = {
    {
        // Context 0
        {38.4F, 47.2F, 56.7F, 67.2F, 78.4F, 85.8F, 94.5F, 102.6F},        // C1
        {46.1F, 59.6F, 74.0F, 90.5F, 109.0F, 121.2F, 135.9F, 145.8F},     // C2
        {57.6F, 80.6F, 108.6F, 131.4F, 161.9F, 183.5F, 213.5F, 234.3F},   // C4
        {68.4F, 104.7F, 140.2F, 175.5F, 211.6F, 254.2F, 293.7F, 325.8F},  // C6
        {78.7F, 121.9F, 167.4F, 215.7F, 264.7F, 311.2F, 364.1F, 411.1F},  // C8
    },
    {
        // Context 4096
        {39.7F, 49.3F, 59.8F, 69.7F, 79.1F, 89.1F, 98.6F, 108.8F},        // C1
        {49.1F, 64.3F, 80.5F, 97.1F, 116.6F, 130.9F, 145.3F, 157.2F},     // C2
        {62.3F, 87.7F, 118.6F, 142.4F, 173.0F, 197.9F, 228.4F, 255.4F},   // C4
        {75.1F, 115.4F, 156.5F, 193.1F, 233.5F, 278.9F, 320.1F, 358.1F},  // C6
        {87.9F, 134.3F, 189.7F, 238.6F, 296.0F, 342.8F, 402.1F, 456.0F},  // C8
    },
    {
        // Context 32768
        {42.5F, 51.9F, 61.5F, 71.1F, 82.5F, 92.5F, 103.6F, 112.6F},        // C1
        {54.9F, 69.0F, 83.2F, 99.6F, 120.5F, 135.3F, 151.4F, 163.7F},      // C2
        {73.6F, 96.9F, 125.9F, 150.1F, 185.3F, 212.3F, 243.9F, 266.5F},    // C4
        {92.0F, 128.6F, 167.0F, 206.3F, 249.5F, 298.3F, 339.1F, 370.7F},   // C6
        {110.1F, 152.5F, 201.8F, 256.0F, 321.9F, 376.1F, 432.0F, 490.9F},  // C8
    },
};
static unsigned context_bin(uint32_t context) {
    unsigned bin=0;
    for(unsigned bound=4096;context>=bound && bin<7;bound*=2)++bin;
    return bin;
}
static unsigned min_u(unsigned a,unsigned b){return a<b?a:b;}
static unsigned max_u(unsigned a,unsigned b){return a>b?a:b;}
static float max_f(float a,float b){return a>b?a:b;}
/* MIT Gufo a38917ab986c57f17c97b512f9ed985935f9116d changes only this
 * cost row and the cached-vector probing/skip policy below. Preserve the
 * legacy table and interpolation for retained executors and snapshots. */
static const float cached_vector_c1[8] =
    {38.5F,47.3F,56.1F,65.7F,74.1F,82.2F,89.7F,96.8F};
void lie_qwen_mtp_cycle_costs_for(lie_qwen_mtp_policy policy,uint32_t context,
    uint32_t concurrency,float costs[8]) {
    const unsigned cohort=concurrency<=1?0:concurrency<=2?1:
                          concurrency<=4?2:concurrency<=6?3:4;
    const unsigned interval=context<=4096?0:1;
    const float fraction=interval==0
        ? (float)context/4096.0F
        : (float)(min_u(context,262144U)-4096)/28672.0F;
    for(size_t i=0;i<8;++i) {
        const float low=policy==LIE_QWEN_MTP_POLICY_CACHED_VECTOR &&
            interval==0 && cohort==0 ? cached_vector_c1[i] :
            cycle_ms[interval][cohort][i];
        const float high=cycle_ms[interval+1][cohort][i];
        costs[i]=low+fraction*max_f(high-low,0.0F);
        if(fraction>1.0F && i!=0) {
            const float marginal=high-cycle_ms[interval+1][cohort][i-1];
            costs[i]=max_f(costs[i],costs[i-1]+marginal);
        }
    }
}
void lie_qwen_mtp_cycle_costs(uint32_t context,uint32_t concurrency,float costs[8]) {
    lie_qwen_mtp_cycle_costs_for(LIE_QWEN_MTP_POLICY_LEGACY,context,concurrency,costs);
}
uint32_t lie_qwen_mtp_batch_choose(const lie_qwen_mtp_batch *owner,
    const lie_qwen_mtp_batch_row *rows,size_t count,uint32_t context,
    float (*expected_tokens)(const void *,uint32_t)) {
    if(!owner||!rows||!expected_tokens||!count||count>8)return 0;
    const unsigned bin=context_bin(context);
    const lie_qwen_mtp_batch_cell *cell=&owner->cells[count-1][bin];
    unsigned cap=7;
    for(size_t i=0;i<count;++i) {
        if(!rows[i].acceptance)return 0;
        cap=min_u(cap,rows[i].budget);
    }
    if(cap==0)return 0;
    const bool stable=owner->last_concurrency==count &&
        owner->last_context_bin==bin && owner->stable_cycles>=2;
    if(stable && (cell->samples[0]==0 || cell->cycles%32<2))return 0;
    const bool cached=owner->policy==LIE_QWEN_MTP_POLICY_CACHED_VECTOR;
    if(cached && stable && cell->samples[0]!=0 && cell->samples[1]<2)return 1;
    float costs[8];lie_qwen_mtp_cycle_costs_for(owner->policy,context,
        (uint32_t)count,costs);
    const float scale=cell->samples[0]?cell->milliseconds[0]/costs[0]:1.0F;
    for(unsigned width=0;width<=cap;++width)
        costs[width]=cell->samples[width]>=2?cell->milliseconds[width]:costs[width]*scale;
    float best_score=(float)count/costs[0];
    unsigned best=0;
    for(unsigned width=1;width<=cap;++width) {
        float expected=0;
        for(size_t i=0;i<count;++i)expected+=expected_tokens(rows[i].acceptance,width);
        const float score=expected/costs[width];
        if(score>best_score*1.01F){best_score=score;best=width;}
    }
    if(!cached) {
        unsigned probe=cap;
        for(size_t i=0;i<count;++i)probe=min_u(probe,rows[i].probe_depth);
        if(probe>best && cell->samples[probe]<2)return probe;
    }
    if(cell->cycles%16==2)return min_u(cap,max_u(1U,best+1));
    const unsigned probe_phase=(unsigned)(cell->cycles%16);
    if(cached && stable && (probe_phase==3 || probe_phase==4) &&
       cell->last_drafts!=0 && cell->samples[cell->last_drafts]<2)
        return min_u(cap,cell->last_drafts);
    return best;
}
void lie_qwen_mtp_batch_skip_cycle(lie_qwen_mtp_batch *owner) {
    if(!owner)return;
    owner->last_concurrency=0;
    owner->stable_cycles=0;
}
void lie_qwen_mtp_batch_observe(lie_qwen_mtp_batch *owner,size_t concurrency,
    uint32_t context,uint32_t drafts,float ms) {
    if(!owner||!concurrency||concurrency>8||drafts>7||!isfinite(ms)||ms<=0)return;
    const unsigned bin=context_bin(context);
    const bool same_cohort=owner->last_concurrency==concurrency &&
        owner->last_context_bin==bin;
    owner->stable_cycles=same_cohort?min_u(owner->stable_cycles+1,1000000U):1;
    owner->last_concurrency=concurrency;
    owner->last_context_bin=bin;
    lie_qwen_mtp_batch_cell *cell=&owner->cells[concurrency-1][bin];
    if(!same_cohort||drafts!=cell->last_drafts) {
        cell->last_drafts=drafts;
        ++cell->cycles;
        return;
    }
    cell->last_drafts=drafts;
    unsigned *samples=&cell->samples[drafts];
    float *estimate=&cell->milliseconds[drafts];
    if(*samples<2)*estimate=ms;
    else *estimate+=0.25F*(ms-*estimate);
    *samples=min_u(*samples+1,1000000U);
    ++cell->cycles;
}
