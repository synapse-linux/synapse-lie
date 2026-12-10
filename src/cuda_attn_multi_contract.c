/* SPDX-License-Identifier: MIT */
#include "cuda_attn_multi_internal.h"
#include <stdio.h>

static lie_status bad(lie_error *e,const char *s) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",s);
    return LIE_INVALID;
}
static int valid(lie_cuda_span p,uint64_t n,size_t alignment) {
    uintptr_t a=(uintptr_t)p.data;
    return n?a && !(a%alignment) && p.bytes>=n && n<=SIZE_MAX && n<=UINTPTR_MAX-a:!a && !p.bytes;
}
static int overlap(lie_cuda_span a,uint64_t n,lie_cuda_span b,uint64_t m) {
    uintptr_t p=(uintptr_t)a.data,q=(uintptr_t)b.data;
    return n && m && p<q+m && q<p+n;
}
static lie_cuda_span object(const void *p,size_t n) { return (lie_cuda_span){(void*)p,n}; }
static lie_cuda_span loan(const lie_row_pointer_loan *p) { return (lie_cuda_span){(void*)(uintptr_t)p->address,p->bytes}; }
static lie_cuda_span rows(lie_cuda_span p,uint32_t at,uint32_t n,uint64_t stride) {
    if(!p.data && !p.bytes)return (lie_cuda_span){0};
    return (lie_cuda_span){(char*)p.data+(uint64_t)at*stride,(uint64_t)n*stride};
}
void lie_cuda_attn_multi_views(const lie_cuda_attn_multi_args *a,uint32_t s,
    lie_cuda_attn_prep_args *p,lie_cuda_qsa_score_args *q,lie_cuda_qsa_select_args *k,lie_cuda_attention_args *t) {
    const lie_row_tables_segment *v=a->tables.segments.data;const lie_cuda_span *positions=a->positions.data;
    const lie_row_pointer_loan *loans=v[s].pointers.data;loans+=a->layer*6;
    uint32_t at=0;for(uint32_t i=0;i<s;++i)at+=v[i].rows;
    uint32_t n=v[s].rows,end=v[s].first+n;uint64_t nb=(a->prep.capacity+3)/4;
    uint64_t nch=((a->prep.capacity<2051?a->prep.capacity:2051)+511)/512;
    *p=a->prep;p->rows=n;p->context=end;p->position=positions[s];
    p->projected=rows(p->projected,at,n,13952*2);p->q=rows(p->q,at,n,6144*2);p->iq=rows(p->iq,at,n,512*2);
    p->k=loan(&loans[0]);p->v=loan(&loans[1]);p->k_scales=loan(&loans[2]);p->v_scales=loan(&loans[3]);p->index_keys=loan(&loans[4]);
    *q=a->index;q->rows=n;q->context=end;q->position=positions[s];q->keys=p->index_keys;q->pooled=loan(&loans[5]);
    q->queries=p->iq;q->scores=rows(q->scores,at,n,nb*4);q->row_status=rows(q->row_status,at,n,4);
    q->pool_status=rows(q->pool_status,s,1,4);
    *k=a->selection;k->rows=n;k->context=end;k->position=positions[s];k->scores=q->scores;
    k->ids=rows(k->ids,at,n,2052*4);k->counts=rows(k->counts,at,n,4);k->sparse=rows(k->sparse,at,n,4);k->status=rows(k->status,at,n,4);
    *t=a->attention;t->rows=n;t->context=end;t->position=positions[s];t->q=p->q;
    t->k=p->k;t->v=p->v;t->k_scales=p->k_scales;t->v_scales=p->v_scales;
    t->ids=k->ids;t->counts=k->counts;t->sparse=k->sparse;t->selection_status=k->status;
    t->partial_o=rows(t->partial_o,at,n,nch*6144*4);t->partial_m=rows(t->partial_m,at,n,nch*24*4);t->partial_l=rows(t->partial_l,at,n,nch*24*4);
    t->out=rows(t->out,at,n,6144*2);t->plan_status=rows(t->plan_status,at,n,4);t->chunk_status=rows(t->chunk_status,at,n,4);
}
void lie_cuda_attn_multi_storage_views(const lie_cuda_attn_multi_storage *b,uint32_t s,
    lie_cuda_attn_prep_args *p,lie_cuda_qsa_score_args *q,lie_cuda_qsa_select_args *k,lie_cuda_attention_args *t) {
    lie_cuda_attn_multi_views(b->args,s,p,q,k,t);
    const uint32_t *capacities=b->capacities.data;p->capacity=t->capacity=capacities[s];
}
static void cache_bytes(uint32_t capacity,uint32_t bits,uint64_t sizes[6]) {
    sizes[0]=sizes[1]=(uint64_t)capacity*512*(bits?bits:16)/8;
    sizes[2]=sizes[3]=bits?(uint64_t)capacity*32:0;
    sizes[4]=(uint64_t)capacity*256;sizes[5]=(uint64_t)((capacity+3)/4)*256;
}
/* Validated primitive descriptors only; used extents shared by both checks. */
static void canonical(const lie_cuda_attn_multi_args *a,const lie_row_tables_info *z,
    lie_cuda_span guard,const lie_cuda_attn_multi_storage *storage,lie_cuda_span out[33],uint64_t used[33]) {
    const lie_cuda_attn_prep_args *p=&a->prep;const lie_cuda_qsa_score_args *q=&a->index;
    const lie_cuda_qsa_select_args *k=&a->selection;const lie_cuda_attention_args *t=&a->attention;
    lie_cuda_attn_prep_sizes ps;lie_cuda_qsa_score_sizes qs;lie_cuda_qsa_select_sizes ks;lie_cuda_attention_sizes ts;
    lie_cuda_attn_prep_layout(p,&ps,NULL);lie_cuda_qsa_score_layout(q,&qs,NULL);
    lie_cuda_qsa_select_layout(k,&ks,NULL);lie_cuda_attention_layout(t,&ts,NULL);
    const lie_cuda_span spans[]={p->position,p->projected,p->q_scale,p->k_scale,p->i_scale,p->inv_freq,p->q,p->k,p->v,p->k_scales,p->v_scales,p->iq,p->index_keys,p->status,
        q->pooled,q->scale,q->scores,q->pool_status,q->row_status,k->ids,k->counts,k->sparse,k->status,
        t->partial_o,t->partial_m,t->partial_l,t->out,t->plan_status,t->chunk_status,t->status,a->device_ints,a->device_pointers,guard};
    const uint64_t bytes[]={ps.position,ps.projected,ps.q_scale,ps.k_scale,ps.i_scale,ps.inv_freq,ps.q,ps.k,ps.v,ps.k_scales,ps.v_scales,ps.iq,ps.index_keys,ps.status,
        qs.pooled,qs.scale,qs.scores,(uint64_t)z->streams*4,qs.row_status,ks.ids,ks.counts,ks.sparse,ks.status,
        ts.partial_o,ts.partial_m,ts.partial_l,ts.out,ts.plan_status,ts.chunk_status,ts.status,z->i32_bytes,z->i64_bytes,guard.data?4:0};
    _Static_assert(sizeof(spans)/sizeof(*spans)==33 && sizeof(bytes)/sizeof(*bytes)==33,"Multi canonical span count");
    for(unsigned i=0;i<33;++i) { out[i]=spans[i];used[i]=bytes[i]; }
    if(storage) {
        uint64_t actual[6];cache_bytes(*(const uint32_t*)storage->capacities.data,p->bits,actual);
        const unsigned fields[]={7,8,9,10,12,14};
        for(unsigned i=0;i<6;++i)used[fields[i]]=actual[i];
        uint64_t nch=((p->capacity<2051?p->capacity:2051)+511)/512;
        used[23]=(uint64_t)p->rows*nch*6144*4;used[24]=used[25]=(uint64_t)p->rows*nch*24*4;
        if(!lie_cuda_attn_multi_uses_score_storage(p->capacity))
            used[16]=0; /* Original AttnScratch.scores is None. */
    }
}
static lie_status inspect(const lie_cuda_attn_multi_args *a,lie_cuda_span guard,const lie_cuda_attn_multi_storage *storage,lie_error *e) {
    if(!a || (uintptr_t)a%_Alignof(lie_cuda_attn_multi_args) || a->abi_version!=1 || a->struct_bytes!=sizeof(*a))
        return bad(e,"Invalid multi attention ABI");
    lie_row_tables_info z;lie_status st=lie_row_tables_layout(&a->tables,&z,e);if(st!=LIE_OK)return st;
    if(z.pointer_fields!=6 || z.auxiliary_fields || z.pointer_alignment<16 || a->layer>=z.layers || z.rows>65535 ||
       !valid(object(a->positions.data,a->positions.bytes),(uint64_t)z.streams*sizeof(lie_cuda_span),_Alignof(lie_cuda_span)) ||
       !valid(a->device_ints,z.i32_bytes,4) || !valid(a->device_pointers,z.i64_bytes,8))
        return bad(e,"Invalid multi attention tables, HOST positions or DEVICE extents");
    const lie_cuda_attn_prep_args *p=&a->prep;const lie_cuda_qsa_score_args *q=&a->index;
    const lie_cuda_qsa_select_args *k=&a->selection;const lie_cuda_attention_args *t=&a->attention;
    lie_cuda_attn_prep_sizes ps;lie_cuda_qsa_score_sizes qs;lie_cuda_qsa_select_sizes ks;lie_cuda_attention_sizes ts;
    const uint32_t *capacities=NULL;
    if(storage) {
        uint64_t n=(uint64_t)z.streams*4;
        if(!valid(object(storage->capacities.data,storage->capacities.bytes),n,_Alignof(uint32_t)) || storage->capacities.bytes!=n ||
           !valid(storage->device_capacities,n,4) || storage->device_capacities.bytes!=n)
            return bad(e,"Invalid multi actual-capacity HOST/DEVICE loans");
        capacities=storage->capacities.data;
        const lie_row_tables_segment *segments=a->tables.segments.data;
        for(uint32_t s=0;s<z.streams;++s)if(!capacities[s] || capacities[s]>p->capacity || segments[s].first+segments[s].rows>capacities[s])
            return bad(e,"Multi stream exceeds its actual cache capacity");
        if(!p->stream || p->rope.data || p->rope.bytes || p->delta.data || p->delta.bytes ||
           q->rope.data || q->rope.bytes || q->delta.data || q->delta.bytes)
            return bad(e,"Invalid multi storage stream or unused rotary loans");
    }
    st=storage?lie_cuda_attn_prep_layout(p,&ps,e):lie_cuda_attn_prep_validate(p,&ps,e);if(st!=LIE_OK)return st;
    st=storage?lie_cuda_qsa_score_layout(q,&qs,e):lie_cuda_qsa_score_validate(q,&qs,e);if(st!=LIE_OK)return st;
    st=storage?lie_cuda_qsa_select_layout(k,&ks,e):lie_cuda_qsa_select_validate(k,&ks,e);if(st!=LIE_OK)return st;
    st=storage?lie_cuda_attention_layout(t,&ts,e):lie_cuda_attention_validate(t,&ts,e);if(st!=LIE_OK)return st;
    if(p->rows!=z.rows || p->rows!=q->rows || p->rows!=k->rows || p->rows!=t->rows ||
       z.max_end>p->capacity || p->context!=p->capacity || q->context!=p->context || k->context!=p->context || t->context!=p->context ||
       p->capacity!=q->capacity || p->capacity!=k->capacity || p->capacity!=t->capacity || p->bits!=t->bits ||
       p->stream!=q->stream || p->stream!=k->stream || p->stream!=t->stream ||
       p->rope_mode || q->rope_mode || p->epsilon!=q->epsilon || p->section_h!=q->section_h || p->section_w!=q->section_w ||
       q->budget!=2048 || k->budget!=2048 || k->ratio!=4)
        return bad(e,"Multi attention geometry, mode or stream differs");
    if(p->position.data!=q->position.data || p->position.data!=k->position.data || p->position.data!=t->position.data ||
       p->index_keys.data!=q->keys.data || p->iq.data!=q->queries.data || p->inv_freq.data!=q->inv_freq.data ||
       q->scores.data!=k->scores.data || p->q.data!=t->q.data || p->k.data!=t->k.data || p->v.data!=t->v.data ||
       p->k_scales.data!=t->k_scales.data || p->v_scales.data!=t->v_scales.data || p->status.data!=t->prep_status.data ||
       k->ids.data!=t->ids.data || k->counts.data!=t->counts.data || k->sparse.data!=t->sparse.data || k->status.data!=t->selection_status.data)
        return bad(e,"Multi attention stage binding differs");
    /* All common used spans in one canonical order. Pool status extends to N.
     * Cache fields and position in this list describe stream0 of selected layer. */
    lie_cuda_span spans[33];uint64_t bytes[33];canonical(a,&z,guard,storage,spans,bytes);
    if(storage) {
        /* Repeated primitive bindings retain their own loan extents. A common
         * address never authorizes an undersized duplicate descriptor. */
        const lie_cuda_span aliases[]={q->position,q->keys,q->queries,q->inv_freq,k->position,k->scores,
            t->position,t->q,t->k,t->v,t->k_scales,t->v_scales,t->prep_status,t->ids,t->counts,t->sparse,t->selection_status};
        const unsigned roles[]={0,12,11,5,0,16,0,6,7,8,9,10,13,19,20,21,22};
        for(unsigned i=0;i<17;++i)if(!valid(aliases[i],bytes[roles[i]],4))return bad(e,"Invalid duplicate multi storage span");
        const unsigned cache_aliases[]={1,8,9,10,11};
        for(unsigned i=0;i<5;++i)if(aliases[cache_aliases[i]].bytes!=bytes[roles[cache_aliases[i]]])
            return bad(e,"Duplicate multi cache loan differs from its actual extent");
    }
    for(unsigned i=0;i<33;++i) {
        if(!valid(spans[i],bytes[i],i==31?8:4))return bad(e,"Invalid multi attention canonical or guard span");
        for(unsigned j=0;j<i;++j)if(overlap(spans[i],bytes[i],spans[j],bytes[j]))return bad(e,"Multi attention canonical spans overlap");
    }
    const lie_row_tables_segment *v=a->tables.segments.data;const lie_cuda_span *positions=a->positions.data;
    const unsigned fields[]={7,8,9,10,12,14};
    const lie_cuda_span host[]={object(a,sizeof(*a)),object(v,(size_t)z.streams*sizeof(*v)),object(positions,(size_t)z.streams*sizeof(*positions)),
        storage?object(storage,sizeof(*storage)):(lie_cuda_span){0},storage?object(capacities,(size_t)z.streams*4):(lie_cuda_span){0}};
    unsigned host_count=storage?5:3;
    if(storage) {
        for(unsigned h=0;h<host_count;++h) {
            if(overlap(host[h],host[h].bytes,storage->device_capacities,storage->device_capacities.bytes))return bad(e,"Multi DEVICE capacities overlap HOST metadata");
            for(unsigned j=0;j<h;++j)if((h>=3 || j>=3) && overlap(host[h],host[h].bytes,host[j],host[j].bytes))
                return bad(e,"Multi storage HOST metadata overlaps");
        }
        for(unsigned j=0;j<33;++j)if(overlap(storage->device_capacities,storage->device_capacities.bytes,spans[j],bytes[j]))
            return bad(e,"Multi DEVICE capacities overlap a canonical loan");
    }
    for(unsigned h=0;h<host_count;++h)for(unsigned j=0;j<33;++j)
        if(overlap(host[h],host[h].bytes,spans[j],bytes[j]))return bad(e,"Multi attention DEVICE loan overlaps HOST metadata");
    if(positions[0].data!=p->position.data)return bad(e,"Multi attention first position differs");
    for(uint32_t s=0;s<z.streams;++s) {
        if(!valid(positions[s],4,4))return bad(e,"Invalid multi attention stream position loan");
        for(unsigned h=0;h<host_count;++h)if(overlap(positions[s],4,host[h],host[h].bytes))
            return bad(e,"Multi attention stream position overlaps HOST metadata");
        for(uint32_t ss=0;ss<z.streams;++ss) {
            lie_cuda_span hp=object(v[ss].pointers.data,(size_t)z.layers*6*sizeof(lie_row_pointer_loan));
            if(overlap(positions[s],4,hp,hp.bytes))return bad(e,"Multi attention stream position overlaps HOST pointer loans");
        }
        for(unsigned j=0;j<33;++j)if(!(s==0 && j==0) && overlap(positions[s],4,spans[j],bytes[j]))
            return bad(e,"Multi attention stream position overlaps a canonical loan");
        for(uint32_t prev=0;prev<s;++prev)if(overlap(positions[s],4,positions[prev],4))return bad(e,"Multi attention stream positions overlap");
        lie_cuda_span hs=object(v[s].pointers.data,(size_t)z.layers*6*sizeof(lie_row_pointer_loan));
        if(storage) {
            if(overlap(positions[s],4,storage->device_capacities,storage->device_capacities.bytes) ||
               overlap(hs,hs.bytes,storage->device_capacities,storage->device_capacities.bytes))
                return bad(e,"Multi DEVICE capacities overlap position or HOST pointer loans");
            for(unsigned h=3;h<host_count;++h)if(overlap(hs,hs.bytes,host[h],host[h].bytes))
                return bad(e,"Multi storage metadata overlaps HOST pointer loans");
        }
        for(unsigned j=0;j<33;++j)if(overlap(hs,hs.bytes,spans[j],bytes[j]))return bad(e,"Multi attention DEVICE loan overlaps HOST pointer loans");
        const lie_row_pointer_loan *loans=v[s].pointers.data;
        uint64_t actual[6];if(storage)cache_bytes(capacities[s],p->bits,actual);
        for(uint32_t li=0;li<z.layers;++li)for(unsigned f=0;f<6;++f) {
            lie_cuda_span cache=loan(&loans[li*6+f]);uint64_t n=cache.bytes;
            if(storage && (!valid(cache,actual[f],16) || n!=actual[f]))return bad(e,"Multi cache loan differs from its actual capacity");
            if(li==a->layer) {
                if(!valid(cache,storage?actual[f]:bytes[fields[f]],16))return bad(e,"Invalid multi attention selected cache extent");
                if(s==0 && (cache.data!=spans[fields[f]].data || n!=bytes[fields[f]] ||
                   (storage && spans[fields[f]].bytes!=n)))return bad(e,"Multi attention first cache binding differs");
                if(!storage && n!=bytes[fields[f]])return bad(e,"Multi attention cache loan must describe its exact used extent");
            }
            if(!n)continue;
            for(unsigned h=0;h<host_count;++h)if(overlap(cache,n,host[h],host[h].bytes))return bad(e,"Multi attention cache overlaps HOST metadata");
            if(storage && overlap(cache,n,storage->device_capacities,storage->device_capacities.bytes))return bad(e,"Multi cache overlaps DEVICE capacities");
            for(unsigned j=0;j<33;++j)if(!(li==a->layer && s==0 && j==fields[f]) && overlap(cache,n,spans[j],bytes[j]))
                return bad(e,"Multi attention cache overlaps a canonical loan");
            for(uint32_t ss=0;ss<z.streams;++ss) {
                if(overlap(cache,n,positions[ss],4))return bad(e,"Multi attention cache overlaps a position loan");
                lie_cuda_span hp=object(v[ss].pointers.data,(size_t)z.layers*6*sizeof(lie_row_pointer_loan));
                if(overlap(cache,n,hp,hp.bytes))return bad(e,"Multi attention cache overlaps HOST pointer loans");
                /* Selected numerical caches cannot alias another layer/stream
                 * cache, including the last loan's full used prefix. */
                if(li!=a->layer)continue;
                const lie_row_pointer_loan *other=v[ss].pointers.data;
                for(uint32_t jj=0;jj<z.layers*6;++jj)if(!(ss==s && jj==li*6+f)) {
                    lie_cuda_span o=loan(&other[jj]);
                    if(overlap(cache,n,o,o.bytes))return bad(e,"Multi attention selected caches overlap");
                }
            }
        }
    }
    return LIE_OK;
}
lie_status lie_cuda_attn_multi_validate(const lie_cuda_attn_multi_args *a,lie_error *e) { return inspect(a,(lie_cuda_span){0},NULL,e); }
lie_status lie_cuda_attn_multi_guard_validate(const lie_cuda_attn_multi_args *a,lie_cuda_span g,lie_error *e) {
    if(!g.data)return bad(e,"Missing multi attention upstream guard");
    return inspect(a,g,NULL,e);
}
static lie_status storage_inspect(const lie_cuda_attn_multi_storage *s,lie_cuda_span g,lie_error *e) {
    if(!s || (uintptr_t)s%_Alignof(lie_cuda_attn_multi_storage) || s->abi_version!=1 || s->struct_bytes!=sizeof(*s))
        return bad(e,"Invalid multi storage binding ABI");
    return inspect(s->args,g,s,e);
}
lie_status lie_cuda_attn_multi_storage_validate(const lie_cuda_attn_multi_storage *s,lie_error *e) { return storage_inspect(s,(lie_cuda_span){0},e); }
lie_status lie_cuda_attn_multi_storage_guard_validate(const lie_cuda_attn_multi_storage *s,lie_cuda_span g,lie_error *e) {
    return g.data?storage_inspect(s,g,e):bad(e,"Missing multi storage upstream guard");
}

/* All arguments have already passed their full primitive/enclosing contracts.
 * Numerical common operands are excluded from outer spans by their role, not
 * by pointer equality. Thus another cache can never acquire an alias exception. */
static lie_status outer_validate(const lie_cuda_attn_multi_args *a,lie_cuda_span binding,
    const lie_cuda_attn_multi_storage *storage,const lie_cuda_span *outer,const uint64_t *used,unsigned count,int retained_only,lie_error *e) {
    lie_row_tables_info z;lie_row_tables_layout(&a->tables,&z,NULL);
    lie_cuda_span spans[33];uint64_t bytes[33];canonical(a,&z,(lie_cuda_span){0},storage,spans,bytes);
    for(unsigned i=0;i<33;++i) {
        if(overlap(binding,binding.bytes,spans[i],bytes[i]))return bad(e,"Multi binding overlaps a DEVICE operand");
        for(unsigned j=0;j<count;++j)if((!retained_only || i==30 || i==31) && overlap(spans[i],bytes[i],outer[j],used[j]))
            return bad(e,"Multi operand overlaps an enclosing-stage loan");
    }
    const lie_row_tables_segment *v=a->tables.segments.data;
    const lie_cuda_span *positions=a->positions.data;
    const lie_cuda_span host[]={binding,object(v,(size_t)z.streams*sizeof(*v)),object(positions,(size_t)z.streams*sizeof(*positions)),
        storage?object(storage->capacities.data,storage->capacities.bytes):(lie_cuda_span){0},storage?object(storage,sizeof(*storage)):(lie_cuda_span){0}};
    unsigned host_count=storage?5:3;
    if(storage) {
        for(unsigned i=1;i<host_count;++i)if(overlap(binding,binding.bytes,host[i],host[i].bytes))
            return bad(e,"Multi storage enclosing HOST metadata overlaps");
        if(overlap(binding,binding.bytes,storage->device_capacities,storage->device_capacities.bytes))
            return bad(e,"Multi DEVICE capacities overlap enclosing HOST metadata");
        for(unsigned j=0;j<count;++j)if(overlap(storage->device_capacities,storage->device_capacities.bytes,outer[j],used[j]))
            return bad(e,"Multi DEVICE capacities overlap an enclosing or retained loan");
    }
    for(unsigned i=0;i<host_count;++i)for(unsigned j=0;j<count;++j)
        if(overlap(host[i],host[i].bytes,outer[j],used[j]))return bad(e,"Multi HOST metadata overlaps an enclosing-stage loan");
    for(uint32_t s=0;s<z.streams;++s) {
        if(overlap(positions[s],4,binding,binding.bytes))return bad(e,"Multi position overlaps its HOST binding");
        lie_cuda_span hp=object(v[s].pointers.data,(size_t)z.layers*6*sizeof(lie_row_pointer_loan));
        if(storage && overlap(hp,hp.bytes,binding,binding.bytes))return bad(e,"Multi pointer loans overlap enclosing HOST metadata");
        for(unsigned j=0;j<count;++j) {
            if(overlap(positions[s],4,outer[j],used[j]))return bad(e,"Multi position overlaps an enclosing-stage loan");
            if(overlap(hp,hp.bytes,outer[j],used[j]))return bad(e,"Multi HOST pointer loans overlap an enclosing-stage loan");
        }
        const lie_row_pointer_loan *loans=v[s].pointers.data;
        for(uint32_t li=0;li<z.layers;++li)for(unsigned f=0;f<6;++f) {
            lie_cuda_span p=loan(&loans[li*6+f]);
            if(overlap(p,p.bytes,binding,binding.bytes))return bad(e,"Multi cache overlaps its HOST binding");
            for(unsigned j=0;j<count;++j)if(overlap(p,p.bytes,outer[j],used[j]))
                return bad(e,"Multi cache overlaps an enclosing-stage loan");
        }
    }
    return LIE_OK;
}
lie_status lie_cuda_attn_multi_outer_validate(const lie_cuda_attn_multi_args *a,lie_cuda_span b,
    const lie_cuda_span *p,const uint64_t *n,unsigned count,lie_error *e) {
    return outer_validate(a,b,NULL,p,n,count,0,e);
}
lie_status lie_cuda_attn_multi_retained_validate(const lie_cuda_attn_multi_args *a,lie_cuda_span b,
    const lie_cuda_span *p,const uint64_t *n,unsigned count,lie_error *e) {
    return outer_validate(a,b,NULL,p,n,count,1,e);
}
lie_status lie_cuda_attn_multi_storage_outer_validate(const lie_cuda_attn_multi_storage *s,lie_cuda_span b,
    const lie_cuda_span *p,const uint64_t *n,unsigned count,lie_error *e) {
    return outer_validate(s->args,b,s,p,n,count,0,e);
}
lie_status lie_cuda_attn_multi_storage_retained_validate(const lie_cuda_attn_multi_storage *s,lie_cuda_span b,
    const lie_cuda_span *p,const uint64_t *n,unsigned count,lie_error *e) {
    return outer_validate(s->args,b,s,p,n,count,1,e);
}
