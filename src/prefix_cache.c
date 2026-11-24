/* SPDX-License-Identifier: MIT */
#include "prefix_cache.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
void lie_prefix_cache_init(lie_prefix_cache *c,uint64_t budget){memset(c,0,sizeof(*c));c->sessions=1;
    c->info.requested_bytes=budget;
    c->info.budget_status=budget==LIE_CACHE_RAM_AUTO?LIE_CACHE_RAM_WAITING:
        budget?LIE_CACHE_RAM_EXPLICIT:LIE_CACHE_RAM_OFF;
    if(budget==LIE_CACHE_RAM_AUTO)budget=0;
    c->info.budget_bytes=budget;
    c->info.index_budget_bytes=budget<16u*1024u*1024u?budget:16u*1024u*1024u;
    c->info.utility_policy=LIE_CACHE_UTILITY!=0;c->info.compression_enabled=lie_state_compression_enabled();}
static bool grow(lie_prefix_cache *c){
    unsigned n=c->capacity?c->capacity*2:8;
    if(n<c->capacity||(uint64_t)n*sizeof(lie_prefix_entry)>c->info.index_budget_bytes)return false;
    lie_prefix_entry *p=realloc(c->entries,(size_t)n*sizeof(*p));if(!p)return false;
    memset(p+c->capacity,0,(n-c->capacity)*sizeof(*p));c->entries=p;c->capacity=n;
    c->info.index_bytes=(uint64_t)n*sizeof(*p);return true;
}
static uint64_t metadata_bytes(const lie_cache_metadata *m){return m->text_bytes+m->trailer_bytes+(m->text_bytes?1:0);}
static uint64_t touch(lie_prefix_cache *c){
    if(c->clock==UINT64_MAX){for(unsigned i=0;i<c->capacity;++i){c->entries[i].age=0;lie_retention_init(&c->entries[i].utility,0,false);}c->clock=0;}
    return ++c->clock;
}
static void remove_entry(lie_prefix_cache *c,unsigned i){
    lie_prefix_entry *e=&c->entries[i];if(!e->state)return;
    uint64_t meta=metadata_bytes(&e->metadata),bytes=lie_state_bytes(e->state)+meta;assert(c->info.retained_bytes>=bytes&&c->info.entries);
    c->info.retained_bytes-=bytes;c->info.expanded_bytes-=lie_state_expanded_bytes(e->state)+meta;
    lie_cache_metadata_clear(&e->metadata);
    --c->info.entries;lie_state_destroy(&e->state);e->age=0;
}
static bool extends(const lie_state *old,const int32_t *tokens,size_t n,const unsigned char *scope){
    const lie_state_layout *l=lie_state_description(old);
    return l&&lie_state_scope_equal(old,scope)&&tokens&&l->token_count<n&&!memcmp(lie_state_tokens(old),tokens,l->token_count*sizeof(*tokens));
}
static unsigned victim(lie_prefix_cache *c,const int32_t *tokens,size_t n,
                       uint32_t context,const lie_cache_metadata *m,
                       unsigned protected_slot,unsigned complete_slot,const unsigned char *scope){
    unsigned best=c->capacity;
    lie_retention_rank selected={0};
    const uint64_t now=lie_cache_now();
    for(unsigned i=0;i<c->capacity;++i){lie_prefix_entry *e=&c->entries[i];
        if(!e->state)continue;
        const lie_state_layout *layout=lie_state_description(e->state);
        bool superseded=lie_retention_supersedes(lie_state_scope_equal(e->state,scope),
            layout->context_tokens,context,&e->metadata,m,extends(e->state,tokens,n,scope));
        lie_retention_rank candidate=lie_retention_rank_entry(&e->utility,now,layout->token_count,
            lie_state_bytes(e->state)+metadata_bytes(&e->metadata),superseded,e->age,
            i==protected_slot||i==complete_slot);
        if(lie_retention_precedes(candidate,selected)){best=i;selected=candidate;}
    }
    return best;
}
static void refresh_auto(lie_prefix_cache *c,uint64_t state_bytes,
                         uint32_t tokens,uint32_t context) {
    if(c->info.requested_bytes!=LIE_CACHE_RAM_AUTO||
       c->info.budget_status==LIE_CACHE_RAM_UNSUPPORTED)return;
    if(state_bytes>c->info.largest_state_bytes)c->info.largest_state_bytes=state_bytes;
    if(tokens>c->info.observed_tokens)c->info.observed_tokens=tokens;
    if(context)c->info.context_tokens=context;
    uint64_t room=0;
    bool known=lie_cache_ram_host_room(c->info.retained_bytes,&room);
    lie_cache_ram_budget b=lie_cache_ram_resolve(c->info.largest_state_bytes,
        c->sessions,room,known!=0);
    c->info.desired_bytes=b.desired_bytes;c->info.budget_bytes=b.budget_bytes;
    c->info.budget_status=b.status;
    while(c->info.retained_bytes>b.budget_bytes){
        unsigned slot=victim(c,NULL,0,0,NULL,UINT32_MAX,UINT32_MAX,NULL);
        assert(slot<c->capacity);remove_entry(c,slot);++c->info.evictions;
    }
    uint64_t index=b.budget_bytes<16u*1024u*1024u?b.budget_bytes:16u*1024u*1024u;
    /* The independently reported index has its existing16MiB bound. A payload
     * pressure reduction never allocates or compacts an extra index copy. */
    if(index>c->info.index_budget_bytes)c->info.index_budget_bytes=index;
    if(!b.budget_bytes){
        free(c->entries);c->entries=NULL;c->capacity=0;
        c->info.index_bytes=c->info.index_budget_bytes=0;
    }
}
void lie_prefix_cache_auto_unsupported(lie_prefix_cache *c) {
    if(c&&c->info.requested_bytes==LIE_CACHE_RAM_AUTO){
        lie_prefix_cache_clear(c);c->info.budget_bytes=c->info.desired_bytes=0;
        c->info.index_budget_bytes=0;c->info.budget_status=LIE_CACHE_RAM_UNSUPPORTED;
    }
}
static bool continuation(lie_prefix_cache *c,const int32_t *tokens,size_t n,const unsigned char *scope){
    if(!LIE_CACHE_UTILITY)return false;
    for(unsigned i=0;i<c->capacity;++i)if(extends(c->entries[i].state,tokens,n,scope))return true;
    return false;
}
static void installed(lie_prefix_cache *c,unsigned slot,lie_state *state,bool continued){
    lie_prefix_entry *e=&c->entries[slot];e->state=state;e->age=touch(c);lie_retention_init(&e->utility,lie_cache_now(),continued);
    c->info.retained_bytes+=lie_state_bytes(state);c->info.expanded_bytes+=lie_state_expanded_bytes(state);++c->info.entries;
    if(c->info.retained_bytes>c->info.peak_retained_bytes)c->info.peak_retained_bytes=c->info.retained_bytes;
}
void lie_prefix_cache_clear(lie_prefix_cache *c){
    for(unsigned i=0;i<c->capacity;++i)remove_entry(c,i);
    free(c->entries);c->entries=NULL;c->capacity=0;c->info.index_bytes=0;
}
const lie_cache_metadata *lie_prefix_cache_record(lie_prefix_cache *c,const lie_state *s){
    for(unsigned i=0;i<c->capacity;++i)if(s&&c->entries[i].state==s)return &c->entries[i].metadata;
    return NULL;
}
bool lie_prefix_cache_metadata(lie_prefix_cache *c,lie_state *state,const lie_cache_metadata *m){
    if(!lie_cache_metadata_valid(m))return false;
    for(unsigned i=0;i<c->capacity;++i)if(c->entries[i].state==state){
        lie_prefix_entry *e=&c->entries[i];uint64_t old=metadata_bytes(&e->metadata),add=metadata_bytes(m);
        if(add>c->info.budget_bytes-c->info.retained_bytes+old)return false;
        lie_cache_metadata copy={0};if(!lie_cache_metadata_copy(&copy,m))return false;
        lie_cache_metadata_clear(&e->metadata);e->metadata=copy;
        if(!e->metadata.created_at)e->metadata.created_at=lie_cache_now();
        if(!e->metadata.last_used)e->metadata.last_used=e->metadata.created_at;
        e->utility=(lie_retention){.created=e->metadata.created_at,.touched=e->metadata.last_used,
            .hits=e->metadata.hits,.reason=e->metadata.reason};
        c->info.retained_bytes=c->info.retained_bytes-old+add;
        c->info.expanded_bytes=c->info.expanded_bytes-old+add;
        if(c->info.retained_bytes>c->info.peak_retained_bytes)c->info.peak_retained_bytes=c->info.retained_bytes;
        return true;
    }
    return false;
}
lie_state *lie_prefix_cache_match_text_scope(lie_prefix_cache *c,const char *text,size_t bytes,uint32_t flags,const unsigned char scope[32],const lie_cache_metadata **metadata){
    refresh_auto(c,0,0,0);
    lie_prefix_entry *best=NULL;
    for(unsigned i=0;i<c->capacity;++i){lie_prefix_entry *e=&c->entries[i];
        if(e->state&&lie_state_scope_equal(e->state,scope)&&(e->metadata.flags&6u)==(flags&6u)&&e->metadata.text_bytes&&e->metadata.text_bytes<=bytes&&
           (!best||e->metadata.text_bytes>best->metadata.text_bytes)&&!memcmp(e->metadata.text,text,e->metadata.text_bytes))best=e;
    }
    if(metadata)*metadata=best?&best->metadata:NULL;
    return best?best->state:NULL;
}
lie_state *lie_prefix_cache_match_text(lie_prefix_cache *c,const char *text,size_t bytes,uint32_t flags,const lie_cache_metadata **metadata){
    return lie_prefix_cache_match_text_scope(c,text,bytes,flags,NULL,metadata);
}
lie_state *lie_prefix_cache_find_scope(lie_prefix_cache *c,const int32_t *tokens,size_t n,const unsigned char scope[32]){
    for(unsigned i=0;i<c->capacity;++i){lie_state *s=c->entries[i].state;const lie_state_layout *l=lie_state_description(s);
        if(l&&lie_state_scope_equal(s,scope)&&l->token_count==n&&!memcmp(lie_state_tokens(s),tokens,n*sizeof(*tokens)))return s;}
    return NULL;
}
lie_state *lie_prefix_cache_find(lie_prefix_cache *c,const int32_t *tokens,size_t n){return lie_prefix_cache_find_scope(c,tokens,n,NULL);}
void lie_prefix_cache_insert(lie_prefix_cache *c,lie_state *state){
    unsigned char scope[32];if(!lie_state_cache_scope(state,scope))return;
    const lie_state_layout *l=lie_state_description(state);uint64_t bytes=lie_state_bytes(state);
    if(l)refresh_auto(c,lie_state_expanded_bytes(state),l->token_count,l->context_tokens);
    if(!l||bytes>c->info.budget_bytes||lie_state_restore_workspace(state)>c->info.budget_bytes-bytes||
       lie_prefix_cache_find_scope(c,lie_state_tokens(state),l->token_count,scope))return;
    bool continued=continuation(c,lie_state_tokens(state),l->token_count,scope);
    bool full=true;for(unsigned i=0;i<c->capacity;++i)if(!c->entries[i].state)full=false;
    if(full)(void)grow(c);
    if(!c->capacity){++c->info.skipped;return;}
    unsigned slot=c->capacity;
    for(;;){unsigned oldest=victim(c,lie_state_tokens(state),l->token_count,l->context_tokens,NULL,c->capacity,c->capacity,scope);
        for(unsigned i=0;i<c->capacity;++i){if(!c->entries[i].state)slot=i;
        }
        if(slot<c->capacity&&bytes<=c->info.budget_bytes-c->info.retained_bytes)break;
        assert(oldest<c->capacity);remove_entry(c,oldest);++c->info.evictions;
    }
    lie_state_retain(state);installed(c,slot,state,continued);
}
lie_status lie_prefix_cache_restore_scope(lie_prefix_cache *c,lie_sequence *s,const int32_t *tokens,
                                    size_t n,uint32_t chunk,uint32_t flags,const unsigned char scope[32],unsigned *reused,lie_error *error){
    if(!c||!s||!tokens||!n||!chunk||!reused)return LIE_INVALID;
    refresh_auto(c,0,0,0);
    *reused=0;if(!c->info.budget_bytes){
        if(c->info.requested_bytes==LIE_CACHE_RAM_AUTO){++c->info.lookups;++c->info.misses;}
        return LIE_OK;
    }
    ++c->info.lookups;touch(c);unsigned best=c->capacity;size_t longest=0;
    for(unsigned i=0;i<c->capacity;++i){const lie_state_layout *l=lie_state_description(c->entries[i].state);
        /* Extending an unaligned checkpoint would change prefill chunk shapes.
         * Only an exact hit may reuse a short, non-chunk-aligned checkpoint. */
        if(l&&lie_state_scope_equal(c->entries[i].state,scope)&&(c->entries[i].metadata.flags&6u)==(flags&6u)&&l->token_count<=n&&l->token_count>longest&&(l->token_count==n||l->token_count%chunk==0)&&
           !memcmp(tokens,lie_state_tokens(c->entries[i].state),l->token_count*sizeof(*tokens))){best=i;longest=l->token_count;}
    }
    if(best==c->capacity){++c->info.misses;return LIE_OK;}
    /* Expansion is a transient host allocation, admitted in the same budget.
     * Keep the selected checkpoint pinned while evicting only other entries. */
    uint64_t workspace=lie_state_restore_workspace(c->entries[best].state);
    while(workspace>c->info.budget_bytes-c->info.retained_bytes){
        unsigned evict=victim(c,NULL,0,0,NULL,best,UINT32_MAX,NULL);
        if(evict==c->capacity){++c->info.misses;return LIE_OK;}
        remove_entry(c,evict);++c->info.evictions;
    }
    lie_status rc=lie_state_restore(s,c->entries[best].state,error);
    if(rc!=LIE_OK)return rc; /* A failed restoration is never a cache miss. */
    c->entries[best].age=touch(c);lie_retention_hit(&c->entries[best].utility,lie_cache_now());
    c->entries[best].metadata.hits=c->entries[best].utility.hits;c->entries[best].metadata.last_used=c->entries[best].utility.touched;
    ++c->info.hits;c->info.reused_tokens+=longest;*reused=(unsigned)longest;return LIE_OK;
}
lie_status lie_prefix_cache_restore_key(lie_prefix_cache *c,lie_sequence *s,const int32_t *tokens,size_t n,uint32_t chunk,uint32_t flags,unsigned *reused,lie_error *error){
    return lie_prefix_cache_restore_scope(c,s,tokens,n,chunk,flags,NULL,reused,error);
}
lie_status lie_prefix_cache_restore(lie_prefix_cache *c,lie_sequence *s,const int32_t *tokens,
                                    size_t n,uint32_t chunk,unsigned *reused,lie_error *error){
    return lie_prefix_cache_restore_key(c,s,tokens,n,chunk,0,reused,error);
}
lie_status lie_prefix_cache_capture_anchors_scope(lie_prefix_cache *c,lie_sequence *s,const int32_t *tokens,
                                    size_t n,const lie_cache_metadata *metadata,size_t prompt_tokens,uint32_t prompt_flags,
                                    size_t complete_tokens,uint32_t complete_flags,const unsigned char scope[32],lie_error *error){
    if(prompt_tokens>n||complete_tokens>n||((prompt_flags|complete_flags)&~15u))return LIE_INVALID;
    const bool automatic=c->info.requested_bytes==LIE_CACHE_RAM_AUTO&&
        c->info.budget_status!=LIE_CACHE_RAM_UNSUPPORTED;
    if(!automatic&&!c->info.budget_bytes)return LIE_OK;
    lie_state_layout layout;uint64_t bytes=0;
    uint64_t extra=metadata?metadata_bytes(metadata):0;
    if(metadata&&!lie_cache_metadata_valid(metadata))return LIE_INVALID;
    if(automatic){
        lie_status rc=lie_state_plan(s,&layout,&bytes,error);if(rc!=LIE_OK)return rc;
        if(layout.token_count!=n){if(error)snprintf(error->message,sizeof(error->message),"capture token frontier mismatch");return LIE_BACKEND_FAILED;}
        if(extra>UINT64_MAX-bytes)return LIE_RESOURCE_LIMIT;
        refresh_auto(c,bytes+extra,layout.token_count,layout.context_tokens);
        if(!c->info.budget_bytes){++c->info.skipped;return LIE_OK;}
    }
    for(unsigned i=0;i<c->capacity;++i){const lie_state_layout *l=lie_state_description(c->entries[i].state);
        if(l&&lie_state_scope_equal(c->entries[i].state,scope)&&l->token_count==n&&!memcmp(tokens,lie_state_tokens(c->entries[i].state),n*sizeof(*tokens))){
            if(metadata){lie_cache_metadata m=*metadata;
                m.hits=c->entries[i].metadata.hits;m.created_at=c->entries[i].metadata.created_at;m.last_used=c->entries[i].metadata.last_used;
                if(!lie_prefix_cache_metadata(c,c->entries[i].state,&m))++c->info.skipped;}
            return LIE_OK;
        }
    }
    lie_status rc=automatic?LIE_OK:lie_state_plan(s,&layout,&bytes,error);
    if(rc!=LIE_OK)return rc;
    if(layout.token_count!=n){if(error)snprintf(error->message,sizeof(error->message),"capture token frontier mismatch");return LIE_BACKEND_FAILED;}
    if(bytes>c->info.budget_bytes||extra>c->info.budget_bytes-bytes){++c->info.skipped;return LIE_OK;}
    bytes+=extra;
    unsigned keep=UINT32_MAX,complete=UINT32_MAX;size_t longest=0;
    if(prompt_tokens&&prompt_tokens<n){
        for(unsigned i=0;i<c->capacity;++i){lie_prefix_entry *e=&c->entries[i];
            const lie_state_layout *l=lie_state_description(e->state);
            if(l&&l->context_tokens<=layout.context_tokens&&lie_state_scope_equal(e->state,scope)&&l->token_count<=prompt_tokens&&l->token_count>longest&&
               (e->metadata.flags&6u)==(prompt_flags&6u)&&
               !memcmp(lie_state_tokens(e->state),tokens,l->token_count*sizeof(*tokens))){keep=i;longest=l->token_count;}
        }
    }
    if(complete_tokens&&complete_tokens<n){
        for(unsigned i=0;i<c->capacity;++i){lie_prefix_entry *e=&c->entries[i];
            const lie_state_layout *l=lie_state_description(e->state);
            if(l&&l->context_tokens<=layout.context_tokens&&lie_state_scope_equal(e->state,scope)&&
               l->token_count==complete_tokens&&(e->metadata.flags&6u)==(complete_flags&6u)&&
               !memcmp(lie_state_tokens(e->state),tokens,complete_tokens*sizeof(*tokens))){complete=i;break;}
        }
    }
    /* Account distinct anchors before any eviction or capture allocation. A
     * generated state is optional; keeping it must not evict either input. */
    uint64_t room=c->info.budget_bytes-bytes;
    unsigned anchors[2]={keep,complete};
    for(unsigned k=0;k<2;++k){unsigned i=anchors[k];
        if(i>=c->capacity||(k&&i==anchors[0]))continue;
        uint64_t retained=lie_state_bytes(c->entries[i].state)+metadata_bytes(&c->entries[i].metadata);
        if(retained>room){++c->info.skipped;return LIE_OK;}
        room-=retained;
    }
    bool continued=continuation(c,tokens,n,scope);
    bool full=true;for(unsigned i=0;i<c->capacity;++i)if(!c->entries[i].state)full=false;
    if(full)(void)grow(c);
    if(!c->capacity){++c->info.skipped;return LIE_OK;}
    unsigned slot=c->capacity;
    for(;;){
        unsigned oldest=victim(c,tokens,n,layout.context_tokens,metadata,keep,complete,scope);
        for(unsigned i=0;i<c->capacity;++i){
            if(!c->entries[i].state)slot=i;
        }
        if(slot<c->capacity&&bytes<=c->info.budget_bytes-c->info.retained_bytes)break;
        if(oldest==c->capacity){++c->info.skipped;return LIE_OK;}
        remove_entry(c,oldest);++c->info.evictions;
    }
    /* Evict before allocating: retained plus in-progress capture stays within
     * the same byte budget. No extra full-size staging snapshot is created. */
    lie_state *state=NULL;rc=lie_state_capture(s,&layout,c->info.budget_bytes-c->info.retained_bytes,&state,error);
    if(rc==LIE_RESOURCE_LIMIT){++c->info.skipped;return LIE_OK;}
    if(rc!=LIE_OK)return rc;
    if(!lie_state_scope_equal(state,scope)||memcmp(tokens,lie_state_tokens(state),n*sizeof(*tokens))){lie_state_destroy(&state);
        if(error)snprintf(error->message,sizeof(error->message),"captured token contents mismatch");
        return LIE_BACKEND_FAILED;
    }
    assert(lie_state_bytes(state)+extra==bytes);
    if(c->info.compression_enabled){++c->info.compression_attempts;
        if(lie_state_compress(&state,c->info.budget_bytes-c->info.retained_bytes))++c->info.compressed_captures;}
    installed(c,slot,state,continued);
    if(metadata&&!lie_prefix_cache_metadata(c,state,metadata)){remove_entry(c,slot);++c->info.skipped;return LIE_OK;}
    ++c->info.captures;
    return LIE_OK;
}

lie_status lie_prefix_cache_capture_scope(lie_prefix_cache *c,lie_sequence *s,const int32_t *tokens,
    size_t n,const lie_cache_metadata *metadata,size_t prompt_tokens,uint32_t prompt_flags,
    const unsigned char scope[32],lie_error *error){
    return lie_prefix_cache_capture_anchors_scope(c,s,tokens,n,metadata,prompt_tokens,prompt_flags,0,0,scope,error);
}

lie_status lie_prefix_cache_capture_prompt(lie_prefix_cache *c,lie_sequence *s,const int32_t *tokens,size_t n,const lie_cache_metadata *metadata,size_t prompt_tokens,uint32_t prompt_flags,lie_error *error){
    return lie_prefix_cache_capture_scope(c,s,tokens,n,metadata,prompt_tokens,prompt_flags,NULL,error);
}
lie_status lie_prefix_cache_capture_ex(lie_prefix_cache *c,lie_sequence *s,const int32_t *tokens,
                                      size_t n,const lie_cache_metadata *metadata,lie_error *error){
    return lie_prefix_cache_capture_prompt(c,s,tokens,n,metadata,0,0,error);
}
lie_status lie_prefix_cache_capture(lie_prefix_cache *c,lie_sequence *s,const int32_t *tokens,size_t n,lie_error *error){
    return lie_prefix_cache_capture_ex(c,s,tokens,n,NULL,error);
}
