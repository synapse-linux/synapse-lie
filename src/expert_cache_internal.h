/* SPDX-License-Identifier: MIT */
#ifndef LIE_EXPERT_CACHE_INTERNAL_H
#define LIE_EXPERT_CACHE_INTERNAL_H
#include "lie/expert_cache.h"
#include "lie/io.h"
#include <pthread.h>

enum { EC_EMPTY,EC_LOADING,EC_READY };
enum { ER_FREE,ER_WAIT,ER_BORROWED,ER_RETIRING,ER_UNCERTAIN };
enum { EB_FREE,EB_READ,EB_COPY,EB_UNCERTAIN };
#define EC_ALIGN 4096u
#define EC_STAGE_COUNT 2u

typedef struct {
    uint32_t key,state,pinned,part,holds[3];
    uint64_t used,sequence,offset,issued,completed;
    uint32_t inflight,prefetched;
} ec_slot;
typedef struct {
    uint64_t generation;
    uint32_t state,kind,count;
    void *event;
    uint32_t *map;
} ec_request;
typedef struct {
    lie_weight_source source;
    unsigned char *destination;
    uint64_t offset,physical_bytes;
    uint32_t bytes,payload_offset,direct,refused;
} ec_read;
typedef struct {
    uint32_t state,slot,part,bytes;
    uint64_t offset;
    void *raw,*event;
    unsigned char *aligned;
    lie_io_ticket ticket;
    uint32_t borrowed;
} ec_buffer;
struct lie_expert_cache {
    pthread_t owner;
    lie_expert_cache_options options;
    lie_expert_cache_sizes sizes;
    lie_expert_cache_backend backend;
    lie_expert_priority_rules rules;
    lie_expert_cache_info info;
    lie_io *io;
    lie_expert_source *sources;
    uint32_t source_count;
    ec_slot *slots;
    ec_request *requests;
    uint32_t *key_slot,*proposed_key_slot,*proposal,*maps,*background_keys;
    lie_expert_priority_slot *priority;
    void *parts[LIE_EXPERT_CACHE_PARTS];
    ec_buffer buffers[EC_STAGE_COUNT];
    uint64_t clock,generation,sequence;
    uint32_t direct,drained,guard_layer,guard_valid;
    lie_error error;
};
lie_status ec_fail(lie_error *,lie_status,const char *);
lie_status ec_owner(lie_expert_cache *,lie_error *);
lie_status ec_poison(lie_expert_cache *,lie_error *,const char *);
uint64_t ec_add(uint64_t,uint64_t);
void ec_drop_request(lie_expert_cache *,ec_request *);
void ec_empty(lie_expert_cache *,uint32_t);
lie_status ec_read_piece(const lie_io_task *,void *,size_t,lie_error *);
lie_status ec_transport_progress(lie_expert_cache *,lie_error *);
#endif
