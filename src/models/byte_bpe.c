/* SPDX-License-Identifier: MIT */
#include "byte_bpe.h"
#include <stdlib.h>

typedef struct { uint32_t id, prev, next, version; } node;
typedef struct { uint32_t rank, left, right, lv, rv, result; } candidate;

static const lie_byte_bpe_merge *find_merge(const lie_byte_bpe_merge *merges,
                                            size_t capacity, uint32_t a,
                                            uint32_t b) {
    uint64_t key=((uint64_t)a<<32)|b;
    size_t slot=lie_byte_bpe_pair_slot(key,capacity);
    while (merges[slot].rank) {
        if (merges[slot].key==key) return &merges[slot];
        slot=(slot+1)&(capacity-1);
    }
    return NULL;
}
static int before(candidate a, candidate b) { return a.rank<b.rank || (a.rank==b.rank && a.left<b.left); }
static void push(candidate *heap, size_t *count, candidate c) {
    size_t i=(*count)++;
    while (i && before(c,heap[(i-1)/2])) { heap[i]=heap[(i-1)/2]; i=(i-1)/2; }
    heap[i]=c;
}
static candidate pop(candidate *heap, size_t *count) {
    candidate out=heap[0], last=heap[--*count]; size_t i=0;
    while (2*i+1<*count) {
        size_t child=2*i+1;
        if (child+1<*count && before(heap[child+1],heap[child])) ++child;
        if (!before(heap[child],last)) break;
        heap[i]=heap[child]; i=child;
    }
    if (*count) heap[i]=last;
    return out;
}
static void enqueue(const lie_byte_bpe_merge *merges, size_t capacity,
                    node *nodes, candidate *heap, size_t *count, uint32_t a) {
    if (a==UINT32_MAX) return;
    uint32_t b=nodes[a].next;
    if (b==UINT32_MAX) return;
    const lie_byte_bpe_merge *m=find_merge(merges,capacity,nodes[a].id,nodes[b].id);
    if (m) push(heap,count,(candidate){m->rank,a,b,nodes[a].version,nodes[b].version,m->result});
}

lie_status lie_byte_bpe_piece(const uint32_t byte_ids[256],
                              const lie_byte_bpe_merge *merges,
                              size_t merge_capacity, const unsigned char *text,
                              size_t bytes, int32_t *out, size_t *used) {
    if (!bytes) return LIE_OK;
    if (!byte_ids || !merges || !merge_capacity || !text || !out || !used ||
        bytes>UINT32_MAX || bytes>SIZE_MAX/(3*sizeof(candidate)) ||
        bytes>SIZE_MAX/sizeof(node)) return LIE_INVALID;
    node *nodes=malloc(bytes*sizeof(*nodes));
    /* At most bytes-1 initial candidates plus two per successful merge. */
    candidate *heap=malloc(3*bytes*sizeof(*heap)); size_t count=0;
    if (!nodes || !heap) { free(nodes); free(heap); return LIE_RESOURCE_LIMIT; }
    for (uint32_t i=0; i<bytes; ++i) {
        if (byte_ids[text[i]]==UINT32_MAX) {
            free(nodes); free(heap); return LIE_UNSUPPORTED;
        }
        nodes[i]=(node){byte_ids[text[i]],i?i-1:UINT32_MAX,i+1<bytes?i+1:UINT32_MAX,0};
    }
    for (uint32_t i=0; i<bytes; ++i) enqueue(merges,merge_capacity,nodes,heap,&count,i);
    while (count) {
        candidate c=pop(heap,&count);
        node *a=&nodes[c.left], *b=&nodes[c.right];
        if (a->version!=c.lv || b->version!=c.rv || a->next!=c.right) continue;
        if (c.result==UINT32_MAX) break;
        a->id=c.result; a->next=b->next; ++a->version; ++b->version;
        if (b->next!=UINT32_MAX) nodes[b->next].prev=c.left;
        enqueue(merges,merge_capacity,nodes,heap,&count,a->prev);
        enqueue(merges,merge_capacity,nodes,heap,&count,c.left);
    }
    for (uint32_t i=0; i!=UINT32_MAX; i=nodes[i].next) out[(*used)++]=(int32_t)nodes[i].id;
    free(nodes); free(heap); return LIE_OK;
}
