/* SPDX-License-Identifier: MIT */
#include "lie/round.h"
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

struct lie_round {
    pthread_t owner;
    pthread_mutex_t mutex;
    lie_flow *flow;
    uint32_t quantum, vocabulary, staged, running, loan_active, step_confirmed;
    int finishing;
    lie_flow_reservation reservation;
    lie_flow_ticket device;
    int32_t tokens[LIE_ROUND_MAX_TOKENS];
    uint64_t dispatched, empty, confirmed, published;
};
size_t lie_round_storage(void) { return sizeof(lie_round); }
static int owner(lie_round *r) { return r && pthread_equal(r->owner,pthread_self()); }
lie_flow_status lie_round_create(const lie_round_options *o,lie_round **out) {
    if(!o || !out || *out || !o->flow || !o->quantum || o->quantum>LIE_ROUND_MAX_TOKENS ||
       !o->vocabulary || o->memory_budget_bytes<sizeof(lie_round))return LIE_FLOW_INVALID;
    lie_flow_state s;
    if(lie_flow_snapshot(o->flow,&s)!=LIE_FLOW_OK || s.end!=LIE_FLOW_ACTIVE || s.in_flight || s.device_in_flight ||
       s.chunk_bytes<(size_t)o->quantum*sizeof(int32_t))return LIE_FLOW_INVALID;
    lie_round *r=calloc(1,sizeof(*r));if(!r)return LIE_FLOW_NOMEM;
    if(pthread_mutex_init(&r->mutex,NULL)) { free(r);return LIE_FLOW_NOMEM; }
    r->owner=pthread_self();r->flow=o->flow;r->quantum=o->quantum;r->vocabulary=o->vocabulary;
    *out=r;return LIE_FLOW_OK;
}
/* Caller owns the gate mutex. All flow calls have their own short mutex.
 * Consumers never acquire this gate while holding a flow lock. */
static lie_flow_status flush(lie_round *r) {
    lie_flow_state state;
    if(lie_flow_snapshot(r->flow,&state)!=LIE_FLOW_OK)return LIE_FLOW_INVALID;
    if(state.end!=LIE_FLOW_ACTIVE) { r->staged=0;return LIE_FLOW_CLOSED; }
    while(r->staged) {
        lie_flow_status s;
        if(!r->loan_active) {
            s=lie_flow_reserve(r->flow,r->staged,&r->reservation);
            if(s!=LIE_FLOW_OK) {
                if(s==LIE_FLOW_CLOSED)r->staged=0;
                return s;
            }
            s=lie_flow_begin(r->flow,r->reservation.ticket);
            if(s!=LIE_FLOW_OK) {
                lie_flow_abort(r->flow,r->reservation.ticket,1);
                if(s==LIE_FLOW_CLOSED)r->staged=0;
                return s;
            }
            r->loan_active=1;
        }
        uint32_t n=(uint32_t)r->reservation.tokens;if(n>r->staged)n=r->staged;
        memcpy(r->reservation.data,r->tokens,(size_t)n*sizeof(int32_t));
        s=lie_flow_commit(r->flow,r->reservation.ticket,(size_t)n*sizeof(int32_t),n,!r->running && r->finishing && n==r->staged);
        if(s==LIE_FLOW_OK || s==LIE_FLOW_CLOSED)r->loan_active=0;
        if(s!=LIE_FLOW_OK) {
            if(s==LIE_FLOW_CLOSED)r->staged=0;
            return s;
        }
        r->published+=n;r->staged-=n;
        memmove(r->tokens,r->tokens+n,(size_t)r->staged*sizeof(int32_t));
    }
    if(!r->running && r->finishing) {
        lie_flow_status s=lie_flow_finish(r->flow);
        return s==LIE_FLOW_OK?LIE_FLOW_CLOSED:s;
    }
    return LIE_FLOW_OK;
}
lie_flow_status lie_round_pump(lie_round *r) {
    if(!owner(r))return LIE_FLOW_INVALID;
    pthread_mutex_lock(&r->mutex);lie_flow_status s=r->running?LIE_FLOW_BUSY:flush(r);pthread_mutex_unlock(&r->mutex);return s;
}
lie_flow_status lie_round_begin(lie_round *r) {
    if(!owner(r))return LIE_FLOW_INVALID;
    pthread_mutex_lock(&r->mutex);
    lie_flow_status s=r->running?LIE_FLOW_BUSY:flush(r);
    if(s==LIE_FLOW_OK && r->dispatched==UINT64_MAX)s=LIE_FLOW_INVALID;
    if(s==LIE_FLOW_OK) {
        s=lie_flow_reserve(r->flow,r->quantum,&r->reservation);
        if(s==LIE_FLOW_OK) {
            s=lie_flow_begin(r->flow,r->reservation.ticket);
            if(s==LIE_FLOW_OK)s=lie_flow_hold(r->flow,r->reservation.ticket);
            if(s==LIE_FLOW_OK) {
                r->running=r->loan_active=1;r->step_confirmed=0;r->device=r->reservation.ticket;++r->dispatched;
            } else lie_flow_abort(r->flow,r->reservation.ticket,1);
        }
    }
    pthread_mutex_unlock(&r->mutex);return s;
}
/* Caller holds the gate mutex. Confirmed callbacks may precede more device
 * work in the same window; the independent flow pin protects that lifetime. */
static lie_flow_status emit(lie_round *r,const int32_t *tokens,uint32_t n) {
    if(!r->running || n>r->quantum-r->step_confirmed || (n && !tokens) || n>UINT64_MAX-r->confirmed)return LIE_FLOW_INVALID;
    for(uint32_t i=0;i<n;++i)if(tokens[i]<0 || (uint32_t)tokens[i]>=r->vocabulary)return LIE_FLOW_INVALID;
    if(n)memcpy(r->tokens+r->staged,tokens,(size_t)n*sizeof(int32_t));
    r->staged+=n;r->step_confirmed+=n;r->confirmed+=n;
    lie_flow_status s=flush(r);return s==LIE_FLOW_WOULD_BLOCK?LIE_FLOW_OK:s;
}
static lie_flow_status complete(lie_round *r,int finish) {
    if(!r->running || (finish!=0 && finish!=1))return LIE_FLOW_INVALID;
    if(r->loan_active) {
        lie_flow_status s=lie_flow_return_empty(r->flow,r->reservation.ticket);
        if(s!=LIE_FLOW_OK && s!=LIE_FLOW_CLOSED)return s;
        r->loan_active=0;
    }
    lie_flow_status s=lie_flow_unhold(r->flow,r->device);if(s!=LIE_FLOW_OK)return s;
    if(!r->step_confirmed)++r->empty;
    r->running=0;r->finishing=finish;return flush(r);
}
lie_flow_status lie_round_emit(lie_round *r,const int32_t *tokens,uint32_t n) {
    if(!owner(r))return LIE_FLOW_INVALID;
    pthread_mutex_lock(&r->mutex);lie_flow_status s=emit(r,tokens,n);pthread_mutex_unlock(&r->mutex);return s;
}
lie_flow_status lie_round_complete(lie_round *r,int finish) {
    if(!owner(r))return LIE_FLOW_INVALID;
    pthread_mutex_lock(&r->mutex);lie_flow_status s=complete(r,finish);pthread_mutex_unlock(&r->mutex);return s;
}
lie_flow_status lie_round_accept(lie_round *r,const int32_t *tokens,uint32_t n,int finish) {
    if(!owner(r) || (finish!=0 && finish!=1))return LIE_FLOW_INVALID;
    pthread_mutex_lock(&r->mutex);lie_flow_status s=emit(r,tokens,n);
    if(s==LIE_FLOW_OK || s==LIE_FLOW_CLOSED) {
        s=complete(r,finish);
        lie_flow_state state;lie_flow_snapshot(r->flow,&state);
        if(s==LIE_FLOW_WOULD_BLOCK || (s==LIE_FLOW_CLOSED && state.end==LIE_FLOW_COMPLETE))s=LIE_FLOW_OK;
    }
    pthread_mutex_unlock(&r->mutex);return s;
}
lie_flow_status lie_round_finish(lie_round *r) {
    if(!owner(r))return LIE_FLOW_INVALID;
    pthread_mutex_lock(&r->mutex);lie_flow_status s;
    if(r->running)s=LIE_FLOW_BUSY;
    else { r->finishing=1;s=flush(r); }
    pthread_mutex_unlock(&r->mutex);return s;
}
lie_flow_status lie_round_fail(lie_round *r,int error) {
    if(!owner(r) || !error)return LIE_FLOW_INVALID;
    pthread_mutex_lock(&r->mutex);
    lie_flow_status s=r->loan_active?lie_flow_abort(r->flow,r->reservation.ticket,error):lie_flow_fail(r->flow,error);
    if(s==LIE_FLOW_OK || s==LIE_FLOW_CLOSED) {
        r->loan_active=0;
        if(r->running && lie_flow_unhold(r->flow,r->device)!=LIE_FLOW_OK)s=LIE_FLOW_INVALID;
        else { r->running=0;r->staged=0; }
    }
    pthread_mutex_unlock(&r->mutex);return s;
}
lie_flow_status lie_round_snapshot(lie_round *r,lie_round_info *out) {
    if(!r || !out)return LIE_FLOW_INVALID;
    pthread_mutex_lock(&r->mutex);
    *out=(lie_round_info){r->dispatched,r->empty,r->confirmed,r->published,r->staged,r->running,(uint32_t)r->finishing,sizeof(*r)};
    pthread_mutex_unlock(&r->mutex);return LIE_FLOW_OK;
}
lie_flow_status lie_round_destroy(lie_round **out) {
    if(!out)return LIE_FLOW_INVALID;
    lie_round *r=*out;if(!r)return LIE_FLOW_OK;
    /* All callers are externally quiescent here. No forced retirement. */
    lie_flow_state state;
    if(r->running || r->staged || lie_flow_snapshot(r->flow,&state)!=LIE_FLOW_OK || state.end==LIE_FLOW_ACTIVE)return LIE_FLOW_BUSY;
    if(pthread_mutex_destroy(&r->mutex))return LIE_FLOW_BUSY;
    free(r);*out=NULL;return LIE_FLOW_OK;
}
