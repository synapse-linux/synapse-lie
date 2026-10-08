/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* Original ReadAhead.queue algorithm from TensorFold direct_read.py at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788. Retain the frozen LICENSE/NOTICE.
 * C17 metadata validation, admission and immutable FD ownership are MIT. */
#include "lie/weight_runs.h"
#include <stdio.h>
#include <stdlib.h>
typedef struct {uint32_t file,ordinal;lie_weight_run_item item;} entry;
typedef struct {const lie_weight_file *file;uint32_t ordinal;} file_slot;
static lie_status fail(lie_error *e,lie_status s,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return s;
}
static uint32_t slots(uint32_t n) {uint32_t count=2;while(count<2*n)count*=2;return count;}
lie_status lie_weight_runs_workspace(uint32_t n,size_t *out,lie_error *e) {
    if(!out || !n || n>1048576)return fail(e,LIE_INVALID,"Invalid original weight-run metadata bound");
    uint64_t bytes=(uint64_t)n*sizeof(entry)+(uint64_t)slots(n)*sizeof(file_slot);
    if(bytes>SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original weight-run workspace exceeds address space");
    *out=(size_t)bytes;return LIE_OK;
}
static int compare(const void *x,const void *y) {
    const entry *a=x,*b=y;
    if(a->file!=b->file)return a->file<b->file?-1:1;
    if(a->item.source.offset!=b->item.source.offset)return a->item.source.offset<b->item.source.offset?-1:1;
    return a->ordinal<b->ordinal?-1:a->ordinal>b->ordinal;
}
static int span(const void *p,size_t n,size_t align) {
    uintptr_t a=(uintptr_t)p;return a && !(a%align) && n<=UINTPTR_MAX-a;
}
static int overlap(const void *x,size_t n,const void *y,size_t m) {
    uintptr_t a=(uintptr_t)x,b=(uintptr_t)y;return a<b+m && b<a+n;
}
lie_status lie_weight_runs_build(const lie_weight_run_item *items,uint32_t count,uint32_t max_items,
    void *workspace,size_t workspace_bytes,lie_weight_run_item *ordered,lie_weight_run *runs,uint32_t *run_count,lie_error *e) {
    size_t required;lie_status s=lie_weight_runs_workspace(max_items,&required,e);if(s!=LIE_OK)return s;
    if(count>max_items || workspace_bytes<required ||
       !span(workspace,required,_Alignof(entry)) || !span(run_count,sizeof(*run_count),_Alignof(uint32_t)))
        return fail(e,LIE_INVALID,"Invalid original weight-run workspace or output");
    size_t input_bytes=(size_t)count*sizeof(*items),ordered_bytes=(size_t)max_items*sizeof(*ordered),run_bytes=(size_t)max_items*sizeof(*runs);
    if((count && !span(items,input_bytes,_Alignof(lie_weight_run_item))) ||
       !span(ordered,ordered_bytes,_Alignof(lie_weight_run_item)) || !span(runs,run_bytes,_Alignof(lie_weight_run)))
        return fail(e,LIE_INVALID,"Invalid original weight-run item storage");
    const void *p[]={items,workspace,ordered,runs,run_count};size_t n[]={input_bytes,required,ordered_bytes,run_bytes,sizeof(*run_count)};
    for(unsigned i=0;i<5;++i)for(unsigned j=0;j<i;++j)if(n[i] && n[j] && overlap(p[i],n[i],p[j],n[j]))
        return fail(e,LIE_INVALID,"Original weight-run storage overlaps");
    /* Complete metadata validation precedes any caller-output mutation. */
    for(uint32_t i=0;i<count;++i) {s=lie_weight_source_check(&items[i].source,e);if(s!=LIE_OK)return s;}
    entry *sorted=workspace;file_slot *files=(void*)((unsigned char*)workspace+(size_t)max_items*sizeof(entry));
    uint32_t mask=slots(max_items)-1,files_count=0;
    for(uint32_t i=0;i<=mask;++i)files[i]=(file_slot){0};
    for(uint32_t i=0;i<count;++i) {
        const lie_weight_file *file=items[i].source.file;
        uintptr_t hash=(uintptr_t)file/sizeof(void*);hash^=hash>>17;hash*=0x9e3779b1u;uint32_t at=(uint32_t)hash&mask;
        while(files[at].file && files[at].file!=file)at=(at+1)&mask;
        if(!files[at].file)files[at]=(file_slot){file,files_count++};
        sorted[i]=(entry){files[at].ordinal,i,items[i]};
    }
    qsort(sorted,count,sizeof(*sorted),compare);
    uint32_t nr=0;
    for(uint32_t i=0;i<count;++i) {
        ordered[i]=sorted[i].item;lie_weight_source source=sorted[i].item.source;
        uint64_t end=source.offset+source.bytes;
        lie_weight_run *last=nr?runs+nr-1:NULL;
        uint64_t hi=last?last->source.offset+last->source.bytes:0;
        if(!last || last->source.file!=source.file ||
           (source.offset>hi && source.offset-hi>LIE_WEIGHT_AHEAD_GAP) ||
           end-last->source.offset>LIE_WEIGHT_AHEAD_RUN) {
            runs[nr++]=(lie_weight_run){i,1,source};
        } else {
            ++last->count;if(end>hi)last->source.bytes=end-last->source.offset;
        }
    }
    *run_count=nr;return LIE_OK;
}
