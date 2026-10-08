/* SPDX-License-Identifier: MIT */
/* Accepted replay operand lifetime around TensorFold17c73e18's unchanged
 * gdn_multi front/tree/back. Upstream MIT notice: third_party/TensorFold-LICENSE.
 * Waiting rows retain exact K/V/G/beta bits, never an eager recurrence/re-forward.
 * The normal all-selected path has no DEVICE copy/loan/event/worker. */
#include "cuda_qwen_collective_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return r;
}
static lie_status broken(lie_cuda_qwen_collective *p,lie_error *e,const char *m) {
    p->phase=LIE_QCOL_FAILED;return fail(e,LIE_BACKEND_FAILED,m);
}
static int overlaps(const void *a,uint64_t n,const void *b,uint64_t m) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return n && m && (x<=y?y-x<n:x-y<m);
}
static void row_bytes(lie_cuda_qwen_collective *p,uint64_t sizes[4]) {
    sizes[0]=(uint64_t)p->c->key_heads*128*4;sizes[1]=(uint64_t)p->c->value_heads*128*2;
    sizes[2]=sizes[3]=(uint64_t)p->c->value_heads*4;
}
static uint64_t saved_bytes(lie_cuda_qwen_collective *p,uint32_t rows) {
    uint64_t sizes[4];row_bytes(p,sizes);return (uint64_t)p->view.layout->gdn.core.layers*rows*(sizes[0]+sizes[1]+sizes[2]+sizes[3]);
}
static lie_status copy(lie_cuda_qwen_collective *p,uint32_t slot,uint32_t bank,uint32_t base,uint32_t restoring,lie_error *e) {
    lie_qcol_saved_rows *s=p->replay+slot;uint64_t plane[4];row_bytes(p,plane);
    uint32_t layers=p->view.layout->gdn.core.layers,max=p->view.layout->gdn.core.max_rows;
    if(bank>1 || !s->rows || base>max || s->rows>max-base || !s->data.data || s->data.bytes!=saved_bytes(p,s->rows))
        return fail(e,LIE_INVALID,"Saved GDN operands exceed their complete admitted loan");
    uint64_t at=0;
    for(uint32_t f=0;f<4;++f) {
        uint64_t bytes=(uint64_t)layers*s->rows*plane[f],pitch=(uint64_t)max*plane[f],width=(uint64_t)s->rows*plane[f];
        lie_cuda_span original=p->view.gdn.fields.buffers[LIE_GDN_CYCLE_K+f];
        uint64_t start=((uint64_t)bank*layers*max+base)*plane[f],extent=(uint64_t)(layers-1)*pitch+width;
        lie_cuda_span bank_rows=lie_qcol_slice(original,start,extent),packed=lie_qcol_slice(s->data,at,bytes);
        if(!bank_rows.data || !packed.data || overlaps(original.data,original.bytes,s->data.data,s->data.bytes))
            return fail(e,LIE_INVALID,"Saved GDN transfer aliases or exceeds an original scratch plane");
        if(p->replay_status.copy_submissions==UINT64_MAX || bytes>UINT64_MAX-p->replay_status.copy_bytes)
            return fail(e,LIE_RESOURCE_LIMIT,"Saved GDN transfer counters exhausted");
        cudaError_t r=restoring?cudaMemcpy2DAsync(bank_rows.data,(size_t)pitch,packed.data,(size_t)width,(size_t)width,layers,cudaMemcpyDeviceToDevice,p->stream):
            cudaMemcpy2DAsync(packed.data,(size_t)width,bank_rows.data,(size_t)pitch,(size_t)width,layers,cudaMemcpyDeviceToDevice,p->stream);
        if(r!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(r));
        ++p->replay_status.copy_submissions;p->replay_status.copy_bytes+=bytes;at+=bytes;
    }
    return LIE_OK;
}
lie_status lie_qcol_replay_drop(lie_cuda_qwen_collective *p,uint32_t slot,lie_error *e) {
    lie_qcol_saved_rows *s=p->replay+slot;
    if(!s->data.data && !s->charged && !s->saved.owner)return LIE_OK;
    /* Caller explicitly abandons the retired State or has successfully queued
     * restoration. The allocator preserves all prior same-queue readers. */
    TRY(lie_qcol_retire(p,&s->data,e));
    p->sizes.device_bytes-=s->charged;p->replay_status.device_bytes-=s->charged;
    *s=(lie_qcol_saved_rows){0};return LIE_OK;
}
lie_status lie_qcol_replay_prepare(lie_cuda_qwen_collective *p,const lie_cuda_qwen_collective_window *windows,uint32_t n,lie_error *e) {
    uint32_t selected=0,resuming=0,park=0,resident=0;
    for(uint32_t i=0;i<n;++i)if(!windows[i].prefill)selected|=1u<<windows[i].slot;
    /* Prompt-only work has its separate original prefill scratch and does not
     * flip/overwrite gdn_multi banks. No preservation is needed in that pass. */
    if(!selected)return LIE_OK;
    for(uint32_t i=0;i<p->options.slots;++i)if(p->pending_kept[i]) {
        if(p->replay[i].saved.owner)resuming|=selected&(1u<<i);
        else {resident|=1u<<i;if(!(selected&(1u<<i)))park|=1u<<i;}
    }
    if(!park && !resuming)return LIE_OK;
    uint32_t acquire=park|(resuming?(resident&selected):0),restored_rows=0,new_detached=0,new_restored=0;uint64_t need=0;
    lie_pending_rows_replay info[LIE_QCOL_SLOTS];memset(info,0,sizeof(info));
    for(uint32_t i=0;i<p->options.slots;++i)if(p->pending_kept[i] || p->replay[i].data.data) {
        lie_status read=lie_pending_rows_replay_info(p->view.gdn.core,i+1,info+i,e);
        if(read!=LIE_OK){p->phase=LIE_QCOL_FAILED;return read;}
        lie_qcol_saved_rows *s=p->replay+i;
        if(info[i].count!=p->pending_kept[i] || info[i].count>p->options.depth+1 ||
           info[i].detached!=(s->saved.owner!=NULL) || (info[i].detached &&
           (s->saved.owner!=info[i].saved.owner || s->saved.id!=info[i].saved.id || s->saved.serial!=info[i].saved.serial ||
            s->rows!=info[i].count || s->data.bytes!=saved_bytes(p,s->rows) || !s->data.data)))
            return broken(p,e,"Accepted GDN operand ownership differs from State metadata");
        if(acquire&(1u<<i)) {
            if(s->data.data || s->charged)return broken(p,e,"Resident GDN prefix already owns an unexplained saved loan");
            uint64_t bytes=saved_bytes(p,info[i].count);
            if(bytes>UINT64_MAX-need)return fail(e,LIE_RESOURCE_LIMIT,"Saved GDN operand byte count overflow");
            need+=bytes;
            ++new_detached;
        }
        if(resuming && (selected&(1u<<i)) && info[i].count) {
            if(info[i].count>p->view.layout->gdn.core.max_rows-restored_rows)
                return fail(e,LIE_RESOURCE_LIMIT,"Restored GDN prefixes exceed the original scratch row extent");
            restored_rows+=info[i].count;++new_restored;
        }
    }
    if(need>p->options.device_budget_bytes-p->sizes.device_bytes || need>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Waiting GDN operands exceed the collective DEVICE budget");
    if(new_detached>UINT64_MAX-p->replay_status.detached || new_restored>UINT64_MAX-p->replay_status.restored)
        return fail(e,LIE_RESOURCE_LIMIT,"Saved GDN ownership counters exhausted");
    /* Every pure refusal precedes mutation. From the first resource acquisition
     * onward, any partial copy/allocation/metadata failure poisons and retains
     * all private loans. No implicit rollback/re-forward of accepted State. */
    p->phase=LIE_QCOL_FAILED;
    for(uint32_t i=0;i<p->options.slots;++i)if(acquire&(1u<<i)) {
        lie_qcol_saved_rows *s=p->replay+i;uint64_t bytes=saved_bytes(p,info[i].count);
        lie_status r=lie_qcol_allocate(p,bytes,&s->data,e);
        if(s->data.data){s->rows=info[i].count;s->charged=bytes;p->sizes.device_bytes+=bytes;p->replay_status.device_bytes+=bytes;
            if(p->replay_status.device_bytes>p->replay_status.peak_device_bytes)p->replay_status.peak_device_bytes=p->replay_status.device_bytes;}
        TRY(r);
    }
    /* ALL resident sources are captured before ANY restoration writes a bank.
     * Original row positions can overlap after waiting peers rejoin; compacting
     * by in-place copies would corrupt another accepted prefix. */
    for(uint32_t i=0;i<p->options.slots;++i)if(acquire&(1u<<i))TRY(copy(p,i,info[i].bank,info[i].base,0,e));
    for(uint32_t i=0;i<p->options.slots;++i)if(acquire&(1u<<i)) {
        TRY(lie_pending_rows_replay_detach(p->view.gdn.core,i+1,&p->replay[i].saved,e));
        ++p->replay_status.detached;
    }
    if(resuming) {
        lie_pending_rows_status core;TRY(lie_pending_rows_snapshot(p->view.gdn.core,&core,e));uint32_t base=0;
        /* Use actual original decode segment order. Rebind only HELD indices;
         * queries, front/tree/back, chains, recurrent pointers and convolution
         * acceptance retain their original operations/order. */
        for(uint32_t j=0;j<n;++j)if(!windows[j].prefill) {
            uint32_t i=windows[j].slot;lie_qcol_saved_rows *s=p->replay+i;if(!s->saved.owner)continue;
            TRY(copy(p,i,1u-core.current_parity,base,1,e));
            TRY(lie_pending_rows_replay_attach(p->view.gdn.core,s->saved,base,e));
            base+=s->rows;++p->replay_status.restored;s->saved=(lie_pending_rows_saved){0};
            TRY(lie_qcol_replay_drop(p,i,e));
        }
    }
    return LIE_OK;
}
lie_status lie_qcol_replay_close(lie_cuda_qwen_collective *p,lie_error *e) {
    uint32_t owns=0;
    for(uint32_t i=0;i<p->options.slots;++i)owns|=p->replay[i].data.data!=NULL || p->replay[i].saved.owner!=NULL || p->replay[i].charged!=0;
    if(!owns)return LIE_OK;
    lie_pending_rows_status core;TRY(lie_pending_rows_snapshot(p->view.gdn.core,&core,e));
    /* Enclosing checked close first drains THIS queue. Failed active cycles
     * retain their metadata until their own checked close poisons/releases it. */
    for(uint32_t i=0;i<p->options.slots;++i) {
        lie_qcol_saved_rows *s=p->replay+i;
        if(s->saved.owner && core.phase==LIE_PENDING_IDLE)TRY(lie_pending_rows_remove(p->view.gdn.core,i+1,1,e));
        TRY(lie_qcol_replay_drop(p,i,e));
    }
    return LIE_OK;
}
lie_status lie_cuda_qwen_collective_replay_snapshot(lie_cuda_qwen_collective *p,lie_cuda_qwen_collective_replay_status *out,lie_error *e) {
    TRY(lie_qcol_owner(p,1,e));uintptr_t at=(uintptr_t)out;
    if(!out || at%_Alignof(lie_cuda_qwen_collective_replay_status) || sizeof(*out)>UINTPTR_MAX-at ||
       overlaps(out,sizeof(*out),p,sizeof(*p)))return fail(e,LIE_INVALID,"Invalid saved GDN operand status result");
    lie_cuda_qwen_collective_replay_status s=p->replay_status;s.detached_mask=0;memset(s.rows,0,sizeof(s.rows));
    for(uint32_t i=0;i<p->options.slots;++i)if(p->replay[i].saved.owner){s.detached_mask|=1u<<i;s.rows[i]=p->replay[i].rows;}
    *out=s;return LIE_OK;
}
