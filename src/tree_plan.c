/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* Host schedule policy translated from TensorFold17c73e189f5e6a5304cda7ea37f086f9c49b4788,
 * src/tensorfold/cuda/kernels/gdn.py (_order_slots/schedule/plan_host).
 * Copyright (c) 2026 TensorFold contributors. Original LICENSE/NOTICE:
 * third_party/tensorfold-v061-path/LICENSE and NOTICE. Checked C17 loans,
 * bounded caller workspace and unchanged-output refusal are first-party MIT.
 * No numerical model execution or upstream source modification. */
#include "lie/tree_plan.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>

static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
lie_status lie_tree_plan_layout(const lie_tree_sequence *sequences,uint32_t count,lie_tree_plan_sizes *out,lie_error *e) {
    if(!sequences || !count || count>INT32_MAX || !out)
        return fail(e,LIE_INVALID,"Missing tree sequences or layout output");
    uintptr_t input=(uintptr_t)sequences,output=(uintptr_t)out;
    uint64_t descriptor_bytes=(uint64_t)count*sizeof(*sequences);
    if(input%_Alignof(lie_tree_sequence) || output%_Alignof(lie_tree_plan_sizes) ||
       descriptor_bytes>SIZE_MAX || descriptor_bytes>UINTPTR_MAX-input || sizeof(*out)>UINTPTR_MAX-output)
        return fail(e,LIE_INVALID,"Invalid tree layout descriptor or output loan");
    uint64_t rows=0;uint32_t most=0;
    for(uint32_t i=0;i<count;++i) {
        uint32_t n=sequences[i].rows;
        if(!n || n>INT32_MAX)return fail(e,LIE_INVALID,"Invalid tree sequence row count");
        rows+=n;if(n>most)most=n;
        if(rows>INT32_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Tree plan node indices exceed signed32");
    }
    lie_tree_plan_sizes sizes={(uint32_t)rows,count,most,rows*12,((uint64_t)count+1)*4,((uint64_t)most*11+count+1)*4};
    if(sizes.entries_bytes>SIZE_MAX || sizes.starts_bytes>SIZE_MAX || sizes.workspace_bytes>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Tree plan spans exceed host address size");
    *out=sizes;return LIE_OK;
}
typedef struct { const void *data;size_t bytes; } host_span;
static int valid(host_span s,size_t align) {
    uintptr_t p=(uintptr_t)s.data;return p && p%align==0 && s.bytes<=UINTPTR_MAX-p;
}
static int overlap(host_span a,host_span b) {
    uintptr_t p=(uintptr_t)a.data,q=(uintptr_t)b.data;return p<q+b.bytes && q<p+a.bytes;
}
typedef struct {
    int32_t *tail,*previous,*children,*depth,*dfs,*level,*stack,*position,*last,*slot,*free,*choice;
} work;
static work workspace(void *memory,uint32_t most) {
    int32_t *p=memory;work w;
    w.tail=p;p+=most;w.previous=p;p+=most;w.children=p;p+=most;w.depth=p;p+=most;
    w.dfs=p;p+=most;w.level=p;p+=most;w.stack=p;p+=(size_t)most+1;
    w.position=p;p+=most;w.last=p;p+=most;w.slot=p;p+=most;w.free=p;p+=most;w.choice=p;
    return w;
}
static void orders(const lie_tree_sequence *s,work *w) {
    uint32_t n=s->rows;
    for(uint32_t i=0;i<n;++i) { w->tail[i]=-1;w->children[i]=0;w->depth[i]=0; }
    for(uint32_t i=1;i<n;++i) {
        int32_t parent=s->parents[i];w->previous[i]=w->tail[parent];w->tail[parent]=(int32_t)i;
        ++w->children[parent];w->depth[i]=w->depth[parent]+1;
    }
    uint32_t used=1,at=0;w->stack[0]=0;
    while(used) {
        int32_t node=w->stack[--used];w->dfs[at++]=node;
        for(int32_t child=w->tail[node];child>=0;child=w->previous[child])w->stack[used++]=child;
    }
    /* Stable counting sort is exactly Python's (depth,node) visiting order. */
    memset(w->stack,0,((size_t)n+1)*sizeof(*w->stack));
    for(uint32_t i=0;i<n;++i)++w->stack[w->depth[i]+1];
    for(uint32_t i=1;i<=n;++i)w->stack[i]+=w->stack[i-1];
    for(uint32_t i=0;i<n;++i)w->level[w->stack[w->depth[i]]++]=(int32_t)i;
}
static uint32_t schedule(const lie_tree_sequence *s,work *w,const int32_t *order,uint32_t base,int32_t *entries) {
    uint32_t n=s->rows;
    for(uint32_t i=0;i<n;++i) { w->position[order[i]]=(int32_t)i;w->slot[i]=-1;w->last[i]=-1; }
    for(uint32_t i=1;i<n;++i) {
        int32_t parent=s->parents[i];if(w->position[i]>w->last[parent])w->last[parent]=w->position[i];
    }
    uint32_t used=0,available=0;
    for(uint32_t i=0;i<n;++i) {
        int32_t node=order[i],parent=s->parents[node],source=-1,dest=-1;
        if(parent>=0)source=i && order[i-1]==parent?-2:w->slot[parent];
        if(parent>=0 && w->slot[parent]>=0 && w->last[parent]==(int32_t)i) {
            w->free[available++]=w->slot[parent];w->slot[parent]=-1;
        }
        if(w->children[node]>1 || (w->children[node]==1 && w->position[w->tail[node]]!=(int32_t)i+1)) {
            if(available) {
                uint32_t best=0;for(uint32_t j=1;j<available;++j)if(w->free[j]<w->free[best])best=j;
                dest=w->free[best];w->free[best]=w->free[--available];
            } else {
                dest=(int32_t)used++;if(used>32)return used;
            }
            w->slot[node]=dest;
        }
        if(entries) { entries[3*(size_t)i]=(int32_t)(base+(uint32_t)node);entries[3*(size_t)i+1]=source;entries[3*(size_t)i+2]=dest; }
    }
    return used;
}
lie_status lie_tree_plan_build(const lie_tree_sequence *sequences,uint32_t count,
    int32_t *entries,size_t entries_bytes,int32_t *starts,size_t starts_bytes,void *memory,size_t memory_bytes,
    lie_tree_plan_info *info,lie_error *e) {
    lie_tree_plan_sizes sizes;lie_status status=lie_tree_plan_layout(sequences,count,&sizes,e);if(status!=LIE_OK)return status;
    if(!info || entries_bytes<sizes.entries_bytes || starts_bytes<sizes.starts_bytes || memory_bytes<sizes.workspace_bytes)
        return fail(e,LIE_INVALID,"Short tree plan output or workspace");
    host_span inputs={sequences,(size_t)count*sizeof(*sequences)},outputs[]={
        {entries,(size_t)sizes.entries_bytes},{starts,(size_t)sizes.starts_bytes},
        {memory,(size_t)sizes.workspace_bytes},{info,sizeof(*info)}};
    if(!valid(inputs,_Alignof(lie_tree_sequence)))return fail(e,LIE_INVALID,"Invalid tree sequence descriptor loan");
    for(unsigned i=0;i<4;++i) {
        size_t alignment=i==3?_Alignof(lie_tree_plan_info):_Alignof(int32_t);
        if(!valid(outputs[i],alignment) || overlap(outputs[i],inputs))return fail(e,LIE_INVALID,"Invalid tree plan mutable loan");
        for(unsigned j=0;j<i;++j)if(overlap(outputs[i],outputs[j]))return fail(e,LIE_INVALID,"Tree plan mutable loans overlap");
    }
    for(uint32_t i=0;i<count;++i) {
        host_span parent={sequences[i].parents,(size_t)sequences[i].rows*4};
        if(!valid(parent,_Alignof(int32_t)))return fail(e,LIE_INVALID,"Invalid tree parent loan");
        for(unsigned j=0;j<4;++j)if(overlap(parent,outputs[j]))return fail(e,LIE_INVALID,"Tree input overlaps mutable loan");
        if(sequences[i].parents[0]!=-1)return fail(e,LIE_INVALID,"Tree needs one root at row zero");
        for(uint32_t j=1;j<sequences[i].rows;++j) {
            int32_t p=sequences[i].parents[j];
            if(p<0 || (uint32_t)p>=j)return fail(e,LIE_INVALID,"Tree parents must precede their children");
        }
    }
    work w=workspace(memory,sizes.max_rows);uint32_t most_slots=0;
    /* Prove every sequence fits before touching either output or its info. */
    for(uint32_t i=0;i<count;++i) {
        orders(&sequences[i],&w);uint32_t dfs=schedule(&sequences[i],&w,w.dfs,0,NULL),level=schedule(&sequences[i],&w,w.level,0,NULL);
        uint32_t need=dfs<=level?dfs:level;w.choice[i]=dfs<=level?0:1;
        if(need>32)return fail(e,LIE_RESOURCE_LIMIT,"Tree needs more than32 live state slots");
        if(need>most_slots)most_slots=need;
    }
    uint32_t base=0;starts[0]=0;
    for(uint32_t i=0;i<count;++i) {
        orders(&sequences[i],&w);(void)schedule(&sequences[i],&w,w.choice[i]?w.level:w.dfs,base,entries+3*(size_t)base);
        base+=sequences[i].rows;starts[i+1]=(int32_t)base;
    }
    *info=(lie_tree_plan_info){LIE_TREE_PLAN_ABI,sizeof(*info),sizes.rows,count,most_slots,sizes.max_rows};return LIE_OK;
}
