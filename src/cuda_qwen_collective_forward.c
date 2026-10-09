/* SPDX-License-Identifier: MIT */
/* C17 orchestration of TensorFold forward.py at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788. The existing CUDA numerical
 * translations and their notices are unchanged. One shared model queue. */
#include "cuda_qwen_collective_internal.h"
#include "cuda_output_projection.h"
#include "cuda_gdn_internal.h"
#include "cuda_ple_internal.h"
#include "cuda_attn_internal.h"
#include "lie/cuda_copy.h"
#include "lie/cuda_mtp_input.h"
#include "lie/qwen_mtp_weights.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_cuda_span sub(lie_cuda_span s,uint64_t at,uint64_t n) {return lie_qcol_slice(s,at,n);}
static lie_cuda_span tensor(lie_qcol_batch *b,unsigned i) {return b->b.tensors[i];}
static lie_cuda_span guard(lie_qcol_batch *b) {return sub(b->flags[0],0,4);}
static lie_status sticky(lie_cuda_qwen_collective *p,lie_qcol_batch *b,lie_cuda_span s,uint32_t n,lie_error *e) {
    return lie_qcol_sticky(guard(b),s,n,p->stream,e);
}
static lie_status copy(lie_cuda_qwen_collective *p,lie_cuda_span dst,lie_cuda_span src,uint64_t n,lie_error *e) {
    if(!dst.data || !src.data || n>dst.bytes || n>src.bytes)return LIE_INVALID;
    cudaError_t ce=cudaMemcpyAsync(dst.data,src.data,(size_t)n,cudaMemcpyDeviceToDevice,p->stream);
    if(ce!=cudaSuccess) {if(e)snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(ce));return LIE_BACKEND_FAILED;}return LIE_OK;
}
static lie_cuda_qmm_args mm(lie_cuda_qwen_collective *p,lie_qcol_batch *b,uint32_t n,uint32_t k,const lie_cuda_qwen_matrix *w,lie_cuda_span x,lie_cuda_span xs,lie_cuda_span out) {
    return (lie_cuda_qmm_args){.abi_version=1,.struct_bytes=sizeof(lie_cuda_qmm_args),.m=b->rows,.n=n,.k=k,.input_stride=k,
        .mode=b->b.layout->options.prefill,.stream=p->stream,.words=w->words,.scales=w->scales,.biases=w->biases,.x=x,.sums=xs,.output=out,.kernel_setup=p->kernel_setup};
}
static lie_status hc_args(lie_cuda_qwen_collective *p,lie_qcol_batch *b,const lie_cuda_qwen_hc_weights *w,uint32_t inject,uint32_t mlp,lie_cuda_hc_args *a,lie_error *e) {
    *a=(lie_cuda_hc_args){.abi_version=1,.struct_bytes=sizeof(*a),.rows=b->rows,.dims=p->c->hidden,.streams=p->c->hc_streams,
        .low=p->c->hc_lowrank,.has_inject=inject,.prefill=b->b.layout->options.prefill,.epsilon=(float)p->c->rms_epsilon,.stream=p->stream,.kernel_setup=p->kernel_setup};
    if(lie_cuda_hc_tiled_decode_eligible(a))a->weight_layout=LIE_HC_WEIGHT_TILED;
    const lie_cuda_qwen_matrix *down=a->weight_layout==LIE_HC_WEIGHT_TILED?&w->down_tiled:&w->down;
    const lie_cuda_qwen_matrix *up=a->weight_layout==LIE_HC_WEIGHT_TILED?&w->up_tiled:&w->up;
    a->buffers[LIE_HC_SCALE]=w->scale;
    a->buffers[LIE_HC_DOWN_WORDS]=down->words;a->buffers[LIE_HC_DOWN_SCALES]=down->scales;a->buffers[LIE_HC_DOWN_BIASES]=down->biases;
    a->buffers[LIE_HC_UP_WORDS]=up->words;a->buffers[LIE_HC_UP_SCALES]=up->scales;a->buffers[LIE_HC_UP_BIASES]=up->biases;
    return lie_cuda_qwen_buffers_hc_bind(&b->b,mlp,a,e);
}
static lie_cuda_hc_prompt_profile profile(lie_cuda_qwen_collective *p,const lie_cuda_hc_args *a,const lie_cuda_qwen_hc_weights *w) {
    lie_cuda_hc_prompt_profile q={.abi_version=1,.struct_bytes=sizeof(q)};
    if(p->upmix.passed && lie_cuda_hc_prompt_eligible(a)) {q.upmix=1;q.words=w->up_tiled.words;q.scales=w->up_tiled.scales;q.biases=w->up_tiled.biases;}return q;
}
static lie_cuda_hc_writeback_args writeback(lie_cuda_qwen_collective *p,lie_qcol_batch *b) {
    return (lie_cuda_hc_writeback_args){.abi_version=1,.struct_bytes=sizeof(lie_cuda_hc_writeback_args),.rows=b->rows,.dims=p->c->hidden,.streams=p->c->hc_streams,
        .stream=p->stream,.h=tensor(b,LIE_QWB_H),.hout=tensor(b,LIE_QWB_H),.pss=tensor(b,LIE_QWB_PSS)};
}
static lie_status readout(lie_cuda_qwen_collective *p,lie_qcol_batch *b,const lie_cuda_qwen_hc_weights *w,uint32_t mlp,lie_error *e) {
    lie_cuda_hc_args a;TRY(hc_args(p,b,w,1,mlp,&a,e));
    lie_cuda_hc_prompt_profile q=profile(p,&a,w);
    lie_cuda_hc_writeback_args prev=b->pending_active?b->pending:writeback(p,b);
    if(p->write_norm.passed && lie_cuda_hc_write_norm_prompt_eligible(&a)) {
        TRY(lie_cuda_hc_prompt_block_guard_enqueue(&prev,&a,&q,1,guard(b),e));
    } else {
        /* Original decode uses PART for both the branch's split-K output and
         * the next HC DOWN. Consume the branch before HC overwrites PART.
         * Independent primitive validation permits this temporal reuse. */
        if(prev.mode==4)prev.mode=3;
        TRY(lie_cuda_hc_writeback_guard_enqueue(&prev,guard(b),e));
        TRY(lie_cuda_hc_prompt_guard_enqueue(&a,&q,guard(b),e));
    }
    b->pending_active=0;return LIE_OK;
}
static lie_status out_projection(lie_cuda_qwen_collective *p,lie_qcol_batch *b,const lie_cuda_qwen_matrix *w,uint32_t width,lie_cuda_span x,lie_cuda_span xs,lie_error *e) {
    lie_cuda_qmm_args a=mm(p,b,p->c->hidden,width,w,x,xs,tensor(b,LIE_QWB_BRANCH));
    lie_cuda_qmm_sizes z;TRY(lie_cuda_qmm_plan(&a,&z,e));
    if(!a.mode && z.split_k>1) {a.output_f32=1;a.output=tensor(b,LIE_QWB_PART);}
    TRY(lie_cuda_output_plan(&a,&z,e));a.output=sub(a.output,0,z.output_bytes);
    TRY(a.output_f32?lie_cuda_qmm_partials_guard_enqueue(&a,z.split_k,guard(b),e):lie_cuda_qmm_guarded_enqueue_summed(&a,guard(b),e));
    b->pending=writeback(p,b);b->pending.mode=a.output_f32?4:1;b->pending.parts=a.output_f32?z.split_k:0;
    b->pending.branch=a.output;b->pending.inject=sub(tensor(b,LIE_QWB_INJ_A),0,(uint64_t)b->rows*p->c->hc_streams*2);b->pending_active=1;
    return LIE_OK;
}
/* Exact original in-place [old;new[:keep]] window update, for one State.
 * The retained control storage is private to this ordered owner. */
lie_status lie_qcol_shift_window(lie_cuda_qwen_collective *p,lie_qcol_batch *b,lie_cuda_span *window,const int32_t *kept,const int32_t *host_starts,lie_cuda_span rows,uint32_t n,uint32_t channels,uint32_t taps,uint32_t stride,lie_error *e) {
    lie_cuda_span ptr=sub(b->flags[15],0,8),count=sub(b->flags[16],0,4),starts=sub(b->flags[17],0,8);
    TRY(lie_qcol_fill(ptr,(uint64_t)(uintptr_t)window->data,8,p->stream,e));
    TRY(lie_qcol_fill(count,(uint32_t)*kept,4,p->stream,e));TRY(lie_qcol_fill(starts,(uint64_t)n<<32,8,p->stream,e));
    lie_cuda_window_shift_args a={.abi_version=1,.struct_bytes=sizeof(a),.layers=1,.streams=1,.rows=n,.max_rows=n,.channels=channels,.taps=taps,.row_stride=stride,.layer_stride=(uint64_t)n*stride,
        .launch=p->shift,.stream=p->stream,.window_loans={window,sizeof(*window)},.kept={(void *)kept,4},.starts={(void *)host_starts,8}};
    a.buffers[LIE_WINDOW_SHIFT_NEW]=rows;a.buffers[LIE_WINDOW_SHIFT_TABLE]=ptr;a.buffers[LIE_WINDOW_SHIFT_COUNTS]=count;a.buffers[LIE_WINDOW_SHIFT_STARTS]=starts;
    return lie_cuda_window_shift_guard_enqueue(&a,guard(b),e);
}
static lie_status shift_one(lie_cuda_qwen_collective *p,lie_qcol_batch *b,uint32_t slot,uint32_t plane,lie_cuda_span rows,uint32_t n,uint32_t channels,uint32_t taps,uint32_t stride,lie_error *e) {
    if(p->serial_resources) {
        if(slot || !b->serial)return LIE_INVALID;
        lie_cuda_window_shift_serial_args a={.abi_version=1,.struct_bytes=sizeof(a),.layers=1,.rows=n,.max_rows=n,
            .keep=(uint32_t)p->kept[0],.channels=channels,.taps=taps,.row_stride=stride,.layer_stride=(uint64_t)n*stride,
            .launch=p->shift,.stream=p->stream,.old=p->windows[0][plane],.new_rows=rows};
        return lie_cuda_window_shift_serial_guard_enqueue(&a,guard(b),e);
    }
    return lie_qcol_shift_window(p,b,&p->windows[slot][plane],p->kept+slot,p->starts[slot],rows,n,channels,taps,stride,e);
}
/* Slice only the already produced front tensors. Splitting the original
 * prefill chain does not split/recompute front or the main layer projection. */
static lie_status prefill_part(lie_cuda_qwen_collective *p,lie_qcol_batch *b,const lie_cuda_gdn_args *whole,const lie_cuda_gdn_io_args *back,
    uint32_t at,uint32_t rows,lie_cuda_span in,lie_cuda_span out,lie_error *e) {
    lie_cuda_gdn_args chain=*whole;chain.rows=rows;
    const unsigned fields[]={LIE_GDN_Q,LIE_GDN_K,LIE_GDN_V,LIE_GDN_G,LIE_GDN_BETA,LIE_GDN_Y};
    const uint64_t strides[]={(uint64_t)chain.nk*128*4,(uint64_t)chain.nk*128*4,(uint64_t)chain.nv*128*2,(uint64_t)chain.nv*4,(uint64_t)chain.nv*4,(uint64_t)chain.nv*128*2};
    for(unsigned j=0;j<6;++j)chain.buffers[fields[j]]=sub(whole->buffers[fields[j]],(uint64_t)at*strides[j],(uint64_t)rows*strides[j]);
    chain.buffers[LIE_GDN_STATE_IN]=in;chain.buffers[LIE_GDN_STATE_OUT]=out;
    TRY(lie_cuda_gdn_prefill(&chain,guard(b),e));
    lie_cuda_gdn_io_args part=*back;part.rows=rows;
    uint64_t pitch=(uint64_t)b->b.layout->projection_width*2;
    part.buffers[LIE_GDN_IO_P]=sub(back->buffers[LIE_GDN_IO_P],(uint64_t)at*pitch,(uint64_t)rows*pitch);
    part.buffers[LIE_GDN_IO_Y]=chain.buffers[LIE_GDN_Y];
    part.buffers[LIE_GDN_IO_OUT]=sub(back->buffers[LIE_GDN_IO_OUT],(uint64_t)at*chain.nv*256,(uint64_t)rows*chain.nv*256);
    part.buffers[LIE_GDN_IO_XS]=sub(back->buffers[LIE_GDN_IO_XS],(uint64_t)at*chain.nv*16,(uint64_t)rows*chain.nv*16);
    TRY(lie_cuda_gdn_io_guard_enqueue(&part,guard(b),e));
    const lie_cuda_span checked[]={out,part.buffers[LIE_GDN_IO_OUT],part.buffers[LIE_GDN_IO_XS]};const uint32_t types[]={0,1,0};
    return lie_qcol_finite(checked,types,3,guard(b),p->stream,e);
}
static lie_status gdn_prefill(lie_cuda_qwen_collective *p,lie_qcol_batch *b,const lie_cuda_gdn_cycle_weights *w,lie_error *e) {
    const uint32_t nk=p->c->key_heads,nv=p->c->value_heads,pw=b->b.layout->projection_width,cw=(2*nk+nv)*128;
    const uint64_t conv_bytes=(uint64_t)3*cw*2,rec_bytes=(uint64_t)nv*128*128*4;
    for(uint32_t i=0;i<b->count;++i) {
        lie_qcol_segment s=b->segments[i];lie_cuda_qwen_slot_view *st=p->slots->views+s.slot;
        lie_cuda_span conv=sub(st->conv,p->linear*conv_bytes,conv_bytes);
        const uint64_t sizes[6]={(uint64_t)s.rows*nk*128*4,(uint64_t)s.rows*nk*128*4,(uint64_t)s.rows*nv*128*2,(uint64_t)s.rows*nv*4,(uint64_t)s.rows*nv*4,(uint64_t)s.rows*nv*128*2};
        /* Q,K,V,G,beta exist before front; original Y is allocated after front. */
        for(unsigned j=0;j<5;++j)TRY(lie_qcol_allocate(p,sizes[j],p->temporary+j,e));
        lie_cuda_gdn_io_args f={.abi_version=1,.struct_bytes=sizeof(f),.kind=LIE_GDN_IO_FRONT,.rows=s.rows,.streams=1,.nk=nk,.nv=nv,.launch=p->gdn_io_launch,.stream=p->stream,.conv_loans={p->windows[s.slot]+p->linear,sizeof(conv)}};
        f.buffers[LIE_GDN_IO_P]=sub(tensor(b,LIE_QWB_PROJ),(uint64_t)s.at*pw*2,(uint64_t)s.rows*pw*2);
        f.buffers[LIE_GDN_IO_CONV_TABLE]=sub(tensor(b,LIE_QWB_CONV_PTR),0,8);
        f.buffers[LIE_GDN_IO_SID]=sub(tensor(b,LIE_QWB_SID),0,(uint64_t)s.rows*4);f.buffers[LIE_GDN_IO_WINDOWS]=sub(tensor(b,LIE_QWB_WINDOWS),0,(uint64_t)s.rows*16);
        f.buffers[LIE_GDN_IO_CONV_W]=w->conv_w;f.buffers[LIE_GDN_IO_A_LOG]=w->a_log;f.buffers[LIE_GDN_IO_DT_BIAS]=w->dt_bias;
        for(unsigned j=0;j<5;++j)f.buffers[LIE_GDN_IO_Q+j]=p->temporary[j];
        TRY(lie_qcol_fill(f.buffers[LIE_GDN_IO_CONV_TABLE],(uint64_t)(uintptr_t)conv.data,8,p->stream,e));
        TRY(lie_cuda_gdn_io_guard_enqueue(&f,guard(b),e));
        TRY(lie_qcol_allocate(p,sizes[5],p->temporary+5,e));
        uint32_t cur=p->slots->states[s.slot].cur[p->linear];
        lie_cuda_gdn_args chain={.abi_version=1,.struct_bytes=sizeof(chain),.mode=LIE_GDN_PREFILL,.rows=s.rows,.nk=nk,.nv=nv,.epsilon=w->epsilon,.launch=p->gdn_launch,.stream=p->stream};
        unsigned fields[]={LIE_GDN_Q,LIE_GDN_K,LIE_GDN_V,LIE_GDN_G,LIE_GDN_BETA,LIE_GDN_Y};
        for(unsigned j=0;j<6;++j)chain.buffers[fields[j]]=p->temporary[j];
        chain.buffers[LIE_GDN_STATE_IN]=sub(st->rec,((uint64_t)cur*p->view.layout->state.linear_layers+p->linear)*rec_bytes,rec_bytes);
        chain.buffers[LIE_GDN_STATE_OUT]=sub(st->rec,((uint64_t)(1-cur)*p->view.layout->state.linear_layers+p->linear)*rec_bytes,rec_bytes);
        /* Internal chain is the unchanged full original prefill kernel. Front
         * and back validate their complete operands; state banks are derived
         * from the held typed State, never supplied by an external caller. */
        lie_cuda_gdn_io_args back={.abi_version=1,.struct_bytes=sizeof(back),.kind=LIE_GDN_IO_BACK,.rows=s.rows,.nk=nk,.nv=nv,.epsilon=w->epsilon,.launch=p->gdn_io_launch,.stream=p->stream};
        back.buffers[LIE_GDN_IO_P]=f.buffers[LIE_GDN_IO_P];back.buffers[LIE_GDN_IO_Y]=p->temporary[5];back.buffers[LIE_GDN_IO_NORM_W]=w->norm_w;
        back.buffers[LIE_GDN_IO_OUT]=sub(tensor(b,LIE_QWB_GOUT),(uint64_t)s.at*nv*256,(uint64_t)s.rows*nv*256);
        back.buffers[LIE_GDN_IO_XS]=sub(tensor(b,LIE_QWB_GXS),(uint64_t)s.at*nv*16,(uint64_t)s.rows*nv*16);
        lie_qcol_snapshot *cut=p->checkpoints[s.slot];
        if(cut && cut->interior) {
            if(cut->at!=s.at || !cut->row || cut->row>=s.rows || cut->layers!=p->linear)return LIE_INVALID;
            lie_cuda_span old=chain.buffers[LIE_GDN_STATE_IN],mid=chain.buffers[LIE_GDN_STATE_OUT];
            TRY(prefill_part(p,b,&chain,&back,0,cut->row,old,mid,e));
            /* Original lazy allocation is AFTER the first prefix back. The
             * prefix state is copied before suffix overwrites the old bank. */
            if(!cut->rec.data) {
                TRY(lie_qcol_allocate(p,st->rec.bytes/2,&cut->rec,e));TRY(lie_qcol_allocate(p,st->conv.bytes,&cut->conv,e));
                for(uint32_t li=0;li<p->view.layout->state.linear_layers;++li)cut->conv_windows[li]=sub(cut->conv,(uint64_t)li*conv_bytes,conv_bytes);
            }
            TRY(copy(p,sub(cut->rec,(uint64_t)p->linear*rec_bytes,rec_bytes),mid,rec_bytes,e));
            TRY(copy(p,cut->conv_windows[p->linear],conv,conv_bytes,e));
            lie_cuda_span prefix=sub(f.buffers[LIE_GDN_IO_P],0,(uint64_t)cut->row*pw*2);
            if(p->serial_resources) {
                lie_cuda_window_shift_serial_args shift={.abi_version=1,.struct_bytes=sizeof(shift),.layers=1,
                    .rows=cut->row,.max_rows=cut->row,.keep=cut->row,.channels=cw,.taps=3,.row_stride=pw,
                    .layer_stride=(uint64_t)cut->row*pw,.launch=p->shift,.stream=p->stream,
                    .old=cut->conv_windows[p->linear],.new_rows=prefix};
                TRY(lie_cuda_window_shift_serial_guard_enqueue(&shift,guard(b),e));
            } else TRY(lie_qcol_shift_window(p,b,&cut->conv_windows[p->linear],&cut->kept,cut->starts,
                prefix,cut->row,cw,3,pw,e));
            TRY(prefill_part(p,b,&chain,&back,cut->row,s.rows-cut->row,mid,old,e));
            ++cut->layers;cur=1-cur;
        } else TRY(prefill_part(p,b,&chain,&back,0,s.rows,chain.buffers[LIE_GDN_STATE_IN],chain.buffers[LIE_GDN_STATE_OUT],e));
        TRY(shift_one(p,b,s.slot,p->linear,f.buffers[LIE_GDN_IO_P],s.rows,cw,3,pw,e));
        p->slots->states[s.slot].cur[p->linear]=1-cur;
        for(unsigned j=0;j<6;++j)TRY(lie_qcol_retire(p,p->temporary+j,e));
    }
    return LIE_OK;
}
static lie_status linear(lie_cuda_qwen_collective *p,lie_qcol_batch *b,const lie_cuda_qwen_layer_weights *w,lie_error *e) {
    const lie_qwen_layer_weights *h=lie_qwen_model_weights_layer(p->host,p->layer);if(!h || !h->gdn)return LIE_INVALID;
    const lie_qwen_gdn_weight_layout *l=&h->gdn_layout;
    const uint32_t nk=p->c->key_heads,nv=p->c->value_heads,pw=b->b.layout->projection_width;
    lie_cuda_gdn_cycle_weights weights={lie_cuda_qwen_branch_parameter(&w->branch,0,l->conv_offset,(uint64_t)(2*nk+nv)*128*4*2),lie_cuda_qwen_branch_parameter(&w->branch,1,l->a_log_offset,(uint64_t)nv*4),
        lie_cuda_qwen_branch_parameter(&w->branch,2,l->dt_bias_offset,(uint64_t)nv*4),lie_cuda_qwen_branch_parameter(&w->branch,3,l->norm_offset,256),(float)p->c->rms_epsilon};
    lie_cuda_span proj=sub(tensor(b,LIE_QWB_PROJ),b->b.layout->options.prefill?0:(uint64_t)p->linear*b->b.layout->options.rows*pw*2,(uint64_t)b->rows*pw*2);
    lie_cuda_qmm_args a=mm(p,b,pw,p->c->hidden,&w->branch.input,tensor(b,LIE_QWB_MIXED),tensor(b,LIE_QWB_XS_MIXED),proj);
    TRY(lie_cuda_qmm_guarded_enqueue_summed(&a,guard(b),e));
    if(b->b.layout->options.prefill)TRY(gdn_prefill(p,b,&weights,e));
    else if(p->serial_resources) {
        if(!b->serial || b->count!=1 || b->segments[0].slot || b->segments[0].at ||
           b->segments[0].rows!=b->rows)return LIE_INVALID;
        TRY(lie_cuda_qwen_serial_resources_gdn_chain(p->serial_resources,p->serial_ticket,p->layer,b->rows,&p->gdn_launch,guard(b),e));
        /* The guarded serial chain records nonfinite final State, BF16 output
         * and FP32 sums in this same sticky guard before the next GPU launch. */
    }
    else {
        lie_cuda_gdn_round_args round;TRY(lie_cuda_gdn_cycle_layer(p->view.gdn.cycle,p->ticket,p->linear,&weights,&round,e));
        if(round.front.buffers[LIE_GDN_IO_P].data!=proj.data)return LIE_INVALID;
        TRY(lie_cuda_gdn_cycle_enqueue(p->view.gdn.cycle,p->ticket,p->linear,&round,guard(b),e));
        const lie_cuda_span *states=round.tree.state_loans.data;
        for(uint32_t at=0;at<b->count;) {uint32_t n=b->count-at;if(n>16)n=16;uint32_t types[16]={0};TRY(lie_qcol_finite(states+at,types,n,guard(b),p->stream,e));at+=n;}
        const lie_cuda_span checked[]={sub(tensor(b,LIE_QWB_GOUT),0,(uint64_t)b->rows*nv*256),sub(tensor(b,LIE_QWB_GXS),0,(uint64_t)b->rows*nv*16)};const uint32_t types[]={1,0};
        TRY(lie_qcol_finite(checked,types,2,guard(b),p->stream,e));
    }
    return out_projection(p,b,&w->branch.output,nv*128,tensor(b,LIE_QWB_GOUT),tensor(b,LIE_QWB_GXS),e);
}
static lie_status attention_args(lie_cuda_qwen_collective *p,lie_qcol_batch *b,const lie_cuda_qwen_layer_weights *w,lie_cuda_attn_block_args *a,lie_error *e) {
    const lie_qwen_layer_weights *h;
    if(b->mtp) {lie_qwen_mtp_weight_view m;TRY(lie_qwen_mtp_weights_view(lie_qwen_model_weights_mtp(p->host),&m,e));h=m.layer;}
    else h=lie_qwen_model_weights_layer(p->host,p->layer);
    if(!h || !h->attention)return LIE_INVALID;
    uint32_t ai=b->mtp?0:p->view.layout->state.attention_index[p->layer],slot=b->segments[0].slot;
    const lie_cuda_qwen_slot_view *st=p->view.states+slot;const lie_qwen_attn_weight_layout *l=&h->attention_layout;
    const lie_cuda_span *cache=b->mtp?st->head_cache:st->cache[ai];lie_cuda_span position=b->mtp?st->mtp_pos:st->pos;
    const uint32_t r=b->rows,t=b->b.layout->options.prefill?(r<256?r:256):r,cap=p->options.capacity;
    uint32_t context=cap; /* Concurrent AttnStep derives actual ends from tables. */
    *a=(lie_cuda_attn_block_args){.abi_version=1,.struct_bytes=sizeof(*a)};
    a->prep=(lie_cuda_attn_prep_args){.abi_version=1,.struct_bytes=sizeof(a->prep),.rows=r,.capacity=cap,.context=context,.bits=p->options.kv_bits,.epsilon=(float)p->c->rms_epsilon,.stream=p->stream,
        .position=position,.projected=tensor(b,LIE_QWB_PA),.q=tensor(b,LIE_QWB_Q),.iq=tensor(b,LIE_QWB_IQ),.k=cache[0],.v=cache[1],.index_keys=cache[4],.status=sub(b->flags[1],0,(uint64_t)r*4)};
    if(p->options.kv_bits) {a->prep.k_scales=cache[2];a->prep.v_scales=cache[3];}
    lie_cuda_attn_prep_sizes z;TRY(lie_cuda_attn_prep_layout(&a->prep,&z,e));
    a->prep.q_scale=lie_cuda_qwen_branch_parameter(&w->branch,0,l->q_offset,z.q_scale);a->prep.k_scale=lie_cuda_qwen_branch_parameter(&w->branch,1,l->k_offset,z.k_scale);
    a->prep.i_scale=lie_cuda_qwen_branch_parameter(&w->branch,2,l->iq_offset,z.i_scale);a->prep.inv_freq=lie_cuda_qwen_branch_parameter(&w->branch,4,l->inv_offset,z.inv_freq);
    a->index=(lie_cuda_qsa_score_args){.abi_version=1,.struct_bytes=sizeof(a->index),.rows=t,.capacity=cap,.context=context,.budget=2048,.epsilon=(float)p->c->rms_epsilon,.stream=p->stream,
        .position=position,.keys=cache[4],.pooled=cache[5],.queries=a->prep.iq,.inv_freq=a->prep.inv_freq,.scores=tensor(b,LIE_QWB_ATTN_SCORES),
        .pool_status=sub(b->flags[2],0,(uint64_t)b->count*4),.row_status=sub(b->flags[3],0,(uint64_t)t*4)};
    lie_cuda_qsa_score_sizes q;TRY(lie_cuda_qsa_score_layout(&a->index,&q,e));a->index.scale=lie_cuda_qwen_branch_parameter(&w->branch,3,l->ik_offset,q.scale);
    a->selection=(lie_cuda_qsa_select_args){.abi_version=1,.struct_bytes=sizeof(a->selection),.rows=t,.capacity=cap,.context=context,.budget=2048,.ratio=4,.stream=p->stream,.position=position,
        .scores=a->index.scores,.ids=tensor(b,LIE_QWB_ATTN_IDS),.counts=tensor(b,LIE_QWB_ATTN_NK),.sparse=tensor(b,LIE_QWB_ATTN_SPARSE),.status=sub(b->flags[4],0,(uint64_t)t*4)};
    a->attention=(lie_cuda_attention_args){.abi_version=1,.struct_bytes=sizeof(a->attention),.rows=t,.capacity=cap,.context=context,.bits=p->options.kv_bits,.stream=p->stream,
        .position=position,.q=a->prep.q,.k=a->prep.k,.v=a->prep.v,.k_scales=a->prep.k_scales,.v_scales=a->prep.v_scales,.ids=a->selection.ids,.counts=a->selection.counts,.sparse=a->selection.sparse,
        .prep_status=a->prep.status,.selection_status=a->selection.status,.partial_o=tensor(b,LIE_QWB_ATTN_PO),.partial_m=tensor(b,LIE_QWB_ATTN_PM),.partial_l=tensor(b,LIE_QWB_ATTN_PL),
        .out=tensor(b,LIE_QWB_ATTN_O),.plan_status=sub(b->flags[5],0,(uint64_t)t*4),.chunk_status=sub(b->flags[6],0,(uint64_t)t*b->b.layout->attention_chunks*4),.status=sub(b->flags[7],0,(uint64_t)t*4)};
    a->gate=(lie_cuda_attn_gate_args){.abi_version=1,.struct_bytes=sizeof(a->gate),.rows=r,.stream=p->stream,.input=a->attention.out,.projected=a->prep.projected,
        .upstream_status=guard(b),.out=tensor(b,LIE_QWB_GATED),.sums=tensor(b,LIE_QWB_XS_GATED),.status=sub(b->flags[8],0,(uint64_t)r*4)};
    a->status=sub(b->flags[9],0,4);a->tile_control=sub(b->flags[10],0,8);a->tile_rows=t;
    return LIE_OK;
}
static lie_status attention_prompt(lie_cuda_qwen_collective *p,lie_qcol_batch *b,lie_cuda_attn_block_args *base,lie_error *e) {
    const uint32_t ai=b->mtp?0:p->view.layout->state.attention_index[p->layer];
    for(uint32_t i=0;i<b->count;++i) {
        lie_qcol_segment s=b->segments[i];const lie_cuda_qwen_slot_view *st=p->view.states+s.slot;
        uint32_t cap=p->capacities[s.slot],host_pos=b->mtp?lie_qcol_mtp_first(p,b,s.slot):p->positions[s.slot],end=host_pos+s.rows;
        const lie_cuda_span *cache=b->mtp?st->head_cache:st->cache[ai];lie_cuda_span position=b->mtp?st->mtp_pos:st->pos;
        lie_cuda_attn_block_args a=*base;a.prep.rows=s.rows;a.prep.context=end;a.prep.position=position;
        a.prep.projected=sub(base->prep.projected,(uint64_t)s.at*13952*2,(uint64_t)s.rows*13952*2);
        a.prep.q=sub(base->prep.q,(uint64_t)s.at*12288,(uint64_t)s.rows*12288);a.prep.iq=sub(base->prep.iq,(uint64_t)s.at*1024,(uint64_t)s.rows*1024);
        a.prep.k=cache[0];a.prep.v=cache[1];a.prep.index_keys=cache[4];
        if(p->options.kv_bits) {a.prep.k_scales=cache[2];a.prep.v_scales=cache[3];}
        lie_cuda_attn_prep_args prep=a.prep;prep.capacity=cap;TRY(lie_cuda_attn_prep_guard_enqueue(&prep,guard(b),e));
        a.index.keys=cache[4];a.index.pooled=cache[5];a.index.context=end;a.index.position=position;
        if(p->options.capacity>2048) {
            lie_cuda_qsa_score_args pool=a.index;pool.rows=s.rows;pool.queries=pool.scores=pool.row_status=(lie_cuda_span){0};
            TRY(lie_cuda_qsa_pool_storage_guarded_enqueue(&pool,cap,prep.status,e));
        } else TRY(lie_cuda_attn_prefill_dense_reset_enqueue(&a,e));
        a.attention.k=prep.k;a.attention.v=prep.v;a.attention.k_scales=prep.k_scales;a.attention.v_scales=prep.v_scales;
        uint32_t previous=0;lie_cuda_span tile_flags=sub(a.tile_control,4,4);
        for(uint32_t at=0;at<s.rows;) {
            uint32_t n=s.rows-at;if(n>256)n=256;
            TRY(lie_cuda_attn_tile_control(&a,at,previous,0,e));
            if(p->options.capacity>2048) {
                lie_cuda_qsa_score_args q=a.index;q.rows=n;q.context=host_pos+at+n;q.position=sub(a.tile_control,0,4);q.queries=sub(a.prep.iq,(uint64_t)at*1024,(uint64_t)n*1024);
                lie_cuda_qsa_select_args sel=a.selection;sel.rows=n;sel.context=q.context;sel.position=q.position;
                TRY(lie_cuda_qsa_rows_storage_guarded_enqueue(&q,cap,tile_flags,e));TRY(lie_cuda_qsa_select_guarded_enqueue(&sel,q.pool_status,q.row_status,e));
            }
            lie_cuda_attention_args t=a.attention;t.rows=n;t.context=host_pos+at+n;t.position=sub(a.tile_control,0,4);
            t.q=sub(a.prep.q,(uint64_t)at*12288,(uint64_t)n*12288);t.out=sub(base->attention.out,(uint64_t)(s.at+at)*12288,(uint64_t)n*12288);
            TRY(lie_cuda_attention_storage_enqueue(&t,cap,e));at+=n;previous=n;
        }
        TRY(lie_cuda_attn_tile_control(&a,s.rows,previous,1,e));TRY(sticky(p,b,tile_flags,1,e));
    }
    return LIE_OK;
}
/* Original Engine.forward and Engine.mtp_forward have no attn_step. Preserve
 * their serial prep/pool/score/
 * select/attention launches even when the multi path has only one member.
 * Cache capacity is physical; scratch strides retain the original shared
 * buffer capacity. No multi tables or prefill tile-position copies belong to
 * this path. Accepted MTP metadata is still published by checked completion. */
static lie_status attention_serial(lie_cuda_qwen_collective *p,lie_qcol_batch *b,lie_cuda_attn_block_args *a,lie_error *e) {
    if((!b->mtp && !p->serial_resources) || b->count!=1 || b->segments[0].at || b->segments[0].rows!=b->rows)return LIE_INVALID;
    uint32_t slot=b->segments[0].slot;
    if(slot>=p->options.slots)return LIE_INVALID;
    uint32_t cap=p->capacities[slot],first=b->mtp?lie_qcol_mtp_first(p,b,slot):p->positions[slot];
    if(first>cap || b->rows>cap-first)return LIE_INVALID;
    uint32_t end=first+b->rows;
    if(p->serial_resources && p->serial_graph_context) {
        if(p->serial_graph_context<end || p->serial_graph_context>cap)return LIE_INVALID;
        end=p->serial_graph_context;
    }
    a->prep.capacity=cap;a->prep.context=end;
    a->index.context=a->selection.context=a->attention.context=end;
    TRY(lie_cuda_attn_prep_guard_enqueue(&a->prep,guard(b),e));
    if(p->options.capacity>2048) {
        lie_cuda_qsa_score_args pool=a->index;
        pool.queries=pool.scores=pool.row_status=(lie_cuda_span){0};
        TRY(lie_cuda_qsa_pool_storage_guarded_enqueue(&pool,cap,a->prep.status,e));
        TRY(lie_cuda_qsa_rows_storage_guarded_enqueue(&a->index,cap,a->prep.status,e));
        TRY(lie_cuda_qsa_select_guarded_enqueue(&a->selection,a->index.pool_status,a->index.row_status,e));
    } else TRY(lie_cuda_attn_prefill_dense_reset_enqueue(a,e));
    TRY(lie_cuda_attention_storage_enqueue(&a->attention,cap,e));
    /* The serial text gate consumes this completed status directly, then its
     * existing post-gate sticky publishes the same attention and gate bits. */
    return b->mtp?sticky(p,b,a->attention.status,1,e):LIE_OK;
}
static lie_status attention(lie_cuda_qwen_collective *p,lie_qcol_batch *b,const lie_cuda_qwen_layer_weights *w,lie_error *e) {
    lie_cuda_attn_block_args a;TRY(attention_args(p,b,w,&a,e));
    lie_cuda_qmm_args proj=mm(p,b,13952,p->c->hidden,&w->branch.input,tensor(b,LIE_QWB_MIXED),tensor(b,LIE_QWB_XS_MIXED),a.prep.projected);
    TRY(lie_cuda_qmm_guarded_enqueue_summed(&proj,guard(b),e));
    if(b->b.layout->options.prefill)TRY(attention_prompt(p,b,&a,e));
    else if(b->serial)TRY(attention_serial(p,b,&a,e));
    else {
        lie_cuda_attn_multi_args m={.abi_version=1,.struct_bytes=sizeof(m),.layer=b->mtp?0:p->view.layout->state.attention_index[p->layer],.tables=b->mtp?p->mtp_tables:p->attn_tables,
            .device_ints=b->mtp?p->mtp_ints:p->attn_ints,.device_pointers=b->mtp?p->mtp_ptrs:p->attn_ptrs,
            .positions={b->mtp?p->mtp_position_loans:p->attn_positions,(uint64_t)b->count*sizeof(lie_cuda_span)},.prep=a.prep,.index=a.index,.selection=a.selection,.attention=a.attention};
        lie_cuda_attn_multi_storage s={1,sizeof(s),&m,{b->mtp?p->mtp_capacities:p->attn_capacities,(uint64_t)b->count*4},b->mtp?p->mtp_caps:p->attn_caps};
        TRY(lie_cuda_attn_multi_storage_guard_enqueue(&s,guard(b),e));TRY(sticky(p,b,a.attention.status,1,e));
    }
    if(!b->mtp && !b->b.layout->options.prefill && b->serial)
        TRY(lie_cuda_attn_gate_serial_attention_enqueue(&a.gate,a.attention.status,e));
    else TRY(lie_cuda_attn_gate_enqueue(&a.gate,e));
    TRY(sticky(p,b,a.gate.status,1,e));
    return out_projection(p,b,&w->branch.output,6144,a.gate.out,a.gate.sums,e);
}
static lie_status ple(lie_cuda_qwen_collective *p,lie_qcol_batch *b,lie_error *e) {
    if(b->pending_active) {lie_cuda_hc_writeback_args prev=b->pending;if(prev.mode==4)prev.mode=3;TRY(lie_cuda_hc_writeback_guard_enqueue(&prev,guard(b),e));b->pending_active=0;}
    const lie_cuda_qwen_ple_weights *w=lie_cuda_qwen_weights_ple(p->weights,0);const lie_qwen_ple_weights *host=lie_qwen_model_weights_ple(p->host,0);
    lie_qwen_ple_weight_layout l;TRY(lie_qwen_ple_weights_layout(host,&l,e));lie_qwen_ngram_info ni;TRY(lie_qwen_ngram_get_info(lie_qwen_ple_weights_ngram(host),&ni,e));
    lie_cuda_ple_args a={.abi_version=LIE_CUDA_PLE_ABI,.struct_bytes=sizeof(a),.rows=b->rows,.dims=p->c->hidden,.streams=p->c->hc_streams,.heads=ni.heads,.head_dim=ni.head_dim,.taps=p->c->ple_kernel,.dilation=p->c->ngram_size,
        .mode=b->b.layout->options.prefill,.table_bits=lie_qwen_ple_weights_table_bits(host),.epsilon=(float)p->c->rms_epsilon,.embedding_scale=w->embedding_scale,.stream=p->stream};
    unsigned bf[]={LIE_QWB_PLE_W,LIE_QWB_PLE_S,LIE_QWB_PLE_B,LIE_QWB_PLE_EMB,LIE_QWB_XS_PLE,LIE_QWB_PLE_KEYS,LIE_QWB_PLE_VALS,LIE_QWB_H};
    for(unsigned j=0;j<8;++j)a.buffers[j]=tensor(b,bf[j]);
    if(a.table_bits==16) {a.buffers[LIE_PLE_WORDS]=tensor(b,LIE_QWB_PLE_V);a.buffers[LIE_PLE_SCALES]=(lie_cuda_span){0};a.buffers[LIE_PLE_BIASES]=(lie_cuda_span){0};}
    const uint32_t wide=p->c->hidden*p->c->hc_streams;
    a.buffers[LIE_PLE_NK]=lie_cuda_qwen_ple_parameter(w,0,0,(uint64_t)wide*4);a.buffers[LIE_PLE_NQ]=lie_cuda_qwen_ple_parameter(w,1,l.query_norm_offset,(uint64_t)wide*4);
    a.buffers[LIE_PLE_NC]=lie_cuda_qwen_ple_parameter(w,2,l.conv_norm_offset,(uint64_t)wide*4);a.buffers[LIE_PLE_CW]=lie_cuda_qwen_ple_parameter(w,3,l.conv_offset,(uint64_t)wide*p->c->ple_kernel*2);
    a.buffers[LIE_PLE_TAIL]=p->view.states[b->segments[0].slot].ple_tail;
    a.buffers[LIE_PLE_GATED]=tensor(b,LIE_QWB_PLE_GATED);a.buffers[LIE_PLE_PSS]=tensor(b,LIE_QWB_PLE_PSS);a.buffers[LIE_PLE_OUT]=tensor(b,LIE_QWB_H);a.buffers[LIE_PLE_NROW]=tensor(b,LIE_QWB_PLE_NROW);
    a.buffers[LIE_PLE_UPSTREAM_STATUS]=guard(b);a.buffers[LIE_PLE_EMBED_STATUS]=sub(b->flags[1],0,4);a.buffers[LIE_PLE_GATE_STATUS]=sub(b->flags[2],0,4);a.buffers[LIE_PLE_STATUS]=sub(b->flags[3],0,4);
    a.key=mm(p,b,wide,ni.heads*ni.head_dim,&w->key,a.buffers[LIE_PLE_X],a.buffers[LIE_PLE_XS],a.buffers[LIE_PLE_KEYS]);
    a.value=mm(p,b,p->c->hidden,ni.heads*ni.head_dim,&w->value,a.buffers[LIE_PLE_X],a.buffers[LIE_PLE_XS],a.buffers[LIE_PLE_VALUES]);
    TRY(lie_cuda_ple_inplace_validate(&a,e));TRY(lie_cuda_ple_embed(&a,e));
    TRY(lie_cuda_qmm_guarded_enqueue_summed(&a.key,a.buffers[LIE_PLE_EMBED_STATUS],e));TRY(lie_cuda_qmm_guarded_enqueue_summed(&a.value,a.buffers[LIE_PLE_EMBED_STATUS],e));TRY(lie_cuda_ple_gate(&a,e));
    for(uint32_t i=0;i<b->count;++i) {
        lie_qcol_segment s=b->segments[i];lie_cuda_ple_args conv=a;conv.rows=s.rows;
        unsigned fields[]={LIE_PLE_H,LIE_PLE_GATED,LIE_PLE_PSS,LIE_PLE_OUT,LIE_PLE_NROW};
        for(unsigned j=0;j<5;++j) {unsigned f=fields[j];uint64_t stride=f==LIE_PLE_PSS?(uint64_t)p->c->hc_streams*4:(uint64_t)wide*2;conv.buffers[f]=sub(a.buffers[f],(uint64_t)s.at*stride,(uint64_t)s.rows*stride);}
        conv.buffers[LIE_PLE_TAIL]=p->view.states[s.slot].ple_tail;TRY(lie_cuda_ple_conv(&conv,e));TRY(sticky(p,b,conv.buffers[LIE_PLE_STATUS],1,e));
    }
    return LIE_OK;
}
static lie_status moe_args(lie_cuda_qwen_collective *p,lie_qcol_batch *b,uint32_t rows,const lie_cuda_qwen_layer_weights *w,lie_cuda_moe_args *a,lie_error *e) {
    *a=(lie_cuda_moe_args){.abi_version=1,.struct_bytes=sizeof(*a),.dims=p->c->hidden,.width=p->c->moe_width,.input_stride=p->c->hidden,.launch=p->experts,.router=w->router,.gate_up=w->gate_up,.down=w->down,.kernel_setup=p->kernel_setup,
        .plan={.abi_version=1,.struct_bytes=sizeof(lie_cuda_expert_plan),.rows=rows,.slots=p->c->top_k+1,.experts=p->c->experts+1,.prefill=b->b.layout->options.moe_prefill,.stream=p->stream}};
    return lie_cuda_qwen_buffers_moe_bind(&b->b,a,e);
}
static lie_cuda_hc_writeback_args moe_pending(lie_cuda_qwen_collective *p,lie_qcol_batch *b,const lie_cuda_moe_args *a,uint32_t at) {
    lie_cuda_hc_writeback_args q=writeback(p,b);q.mode=2;q.slots=p->c->top_k+1;q.inject=sub(tensor(b,LIE_QWB_INJ_M),0,(uint64_t)b->rows*p->c->hc_streams*2);
    q.y_f32=!a->plan.prefill;uint32_t element_bytes=q.y_f32?4:2;
    q.y=sub(a->pair_output,(uint64_t)at*q.slots*p->c->hidden*element_bytes,(uint64_t)b->rows*q.slots*p->c->hidden*element_bytes);
    q.weights=sub(a->weights,(uint64_t)at*q.slots*4,(uint64_t)b->rows*q.slots*4);return q;
}
lie_status lie_qcol_embed(lie_cuda_qwen_collective *p,lie_error *e) {
    const lie_cuda_qwen_global_weights *w=lie_cuda_qwen_weights_global(p->weights);if(!w)return LIE_INVALID;
    for(unsigned i=0;i<2;++i) {lie_qcol_batch *b=p->batch+i;if(!b->rows)continue;
        /* Dedicated serial prompt pieces retain the uniform session guard:
         * the original path can queue another logits=False piece without a
         * sampling HOST frontier. Do not erase a preceding asynchronous fault. */
        if(!p->serial_resources || !p->serial_guard_initialized) {
            TRY(lie_qcol_fill(guard(b),0,4,p->stream,e));
            if(p->serial_resources)p->serial_guard_initialized=1;
        }
        lie_cuda_embedding_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=b->rows,.vocab=p->c->vocab,.dims=p->c->hidden,.copies=p->c->hc_streams,.stream=p->stream,
            .ids=tensor(b,LIE_QWB_IDS),.words=w->embedding.words,.scales=w->embedding.scales,.biases=w->embedding.biases,.output=tensor(b,LIE_QWB_H),.status=sub(b->flags[1],0,4)};
        TRY(lie_cuda_embedding_enqueue(&a,e));TRY(sticky(p,b,a.status,1,e));
    }return LIE_OK;
}
lie_status lie_qcol_layer(lie_cuda_qwen_collective *p,lie_error *e) {
    const lie_cuda_qwen_layer_weights *w=lie_cuda_qwen_weights_layer(p->weights,p->layer);if(!w)return LIE_INVALID;
    for(unsigned role=0;role<2;++role) {lie_qcol_batch *b=p->batch+role;if(!b->rows)continue;
        if(p->c->ple_count && p->layer==p->c->ple_layers[0])TRY(ple(p,b,e));
        TRY(readout(p,b,w->hc,0,e));
        if(p->c->layer_types[p->layer]==LIE_QWEN_LINEAR)TRY(linear(p,b,w,e));else TRY(attention(p,b,w,e));
        TRY(readout(p,b,w->hc+1,1,e));
    }
    lie_qcol_batch *d=p->batch,*b=p->batch+1;lie_cuda_moe_args a;
    if(d->rows && b->rows) {
        TRY(sticky(p,b,guard(d),1,e));TRY(sticky(p,d,guard(b),1,e));TRY(moe_args(p,b,b->rows+d->rows,w,&a,e));
        /* compute_mixed appends decode mixed rows after the prompt prefix. */
        TRY(lie_cuda_copy_guard_enqueue(tensor(d,LIE_QWB_MIXED),sub(tensor(b,LIE_QWB_MIXED),(uint64_t)b->rows*p->c->hidden*2,(uint64_t)d->rows*p->c->hidden*2),
            (uint64_t)d->rows*p->c->hidden*2,guard(b),p->stream,e));
        TRY(lie_cuda_moe_pairs_guard_enqueue(&a,guard(b),e));
        TRY(sticky(p,b,sub(a.plan.counts,8,4),1,e));TRY(sticky(p,d,guard(b),1,e));
        d->pending=moe_pending(p,d,&a,b->rows);d->pending_active=1;b->pending=moe_pending(p,b,&a,0);b->pending_active=1;++p->mixed_layers;
    } else {
        b=d->rows?d:b;TRY(moe_args(p,b,b->rows,w,&a,e));TRY(lie_cuda_moe_pairs_guard_enqueue(&a,guard(b),e));TRY(sticky(p,b,sub(a.plan.counts,8,4),1,e));
        b->pending=moe_pending(p,b,&a,0);b->pending_active=1;
    }
    ++p->moe_launches;if(p->c->layer_types[p->layer]==LIE_QWEN_LINEAR)++p->linear;++p->layer;return LIE_OK;
}
static lie_status finish_batch(lie_cuda_qwen_collective *p,lie_qcol_batch *b,const lie_cuda_qwen_hc_weights *mixer,const lie_cuda_qwen_matrix *head,uint32_t project,lie_error *e) {
        uint32_t prefill=b->b.layout->options.prefill;
        uint32_t wide=p->c->hidden*p->c->hc_streams,psw=(p->c->hidden/256)*p->c->hc_streams;
        TRY(copy(p,tensor(b,LIE_QWB_STREAMS),tensor(b,LIE_QWB_H),(uint64_t)b->rows*wide*2,e));
        lie_cuda_hc_writeback_args pending=b->pending_active?b->pending:writeback(p,b);pending.h=pending.hout=tensor(b,LIE_QWB_STREAMS);
        if(pending.mode==4)pending.mode=3;
        TRY(lie_cuda_hc_writeback_guard_enqueue(&pending,guard(b),e));b->pending_active=0;
        uint32_t rows=prefill?(b->ends_count?b->ends_count:1):b->rows;
        lie_cuda_span selected=tensor(b,LIE_QWB_STREAMS);
        if(prefill && rows==1) {uint32_t at=b->ends_count?b->ends[0]:b->rows-1;selected=sub(selected,(uint64_t)at*wide*2,(uint64_t)wide*2);
            if(at)TRY(copy(p,tensor(b,LIE_QWB_PSS),sub(tensor(b,LIE_QWB_PSS),(uint64_t)at*psw*4,(uint64_t)psw*4),(uint64_t)psw*4,e));
        } else if(prefill) {
            /* Original index_select materializes both gathers before the PSS
             * prefix is overwritten. H is dead after STREAMS was produced. */
            TRY(lie_qcol_select(tensor(b,LIE_QWB_STREAMS),tensor(b,LIE_QWB_H),tensor(b,LIE_QWB_LAST),rows,wide,p->stream,e));
            TRY(lie_qcol_select(tensor(b,LIE_QWB_PSS),tensor(b,LIE_QWB_NORMED),tensor(b,LIE_QWB_LAST),rows,psw*2,p->stream,e));
            TRY(copy(p,tensor(b,LIE_QWB_PSS),tensor(b,LIE_QWB_NORMED),(uint64_t)rows*psw*4,e));selected=tensor(b,LIE_QWB_H);
        }
        uint32_t saved=b->rows;b->rows=rows;lie_cuda_head_args a={.abi_version=1,.struct_bytes=sizeof(a),.upstream_status=guard(b),.status=sub(b->flags[1],0,4)};
        lie_status r=hc_args(p,b,mixer,0,0,&a.mixer,e);b->rows=saved;if(r!=LIE_OK)return r;
        a.mixer.buffers[LIE_HC_H]=selected;
        a.projection=mm(p,b,p->c->vocab,p->c->hidden,head,a.mixer.buffers[LIE_HC_MIXED],a.mixer.buffers[LIE_HC_MIX_SUMS],tensor(b,LIE_QWB_LOGITS));a.projection.m=rows;
        lie_cuda_hc_prompt_profile q=profile(p,&a.mixer,mixer);
        TRY(project?lie_cuda_head_prompt_enqueue(&a,&q,e):lie_cuda_head_readout_enqueue(&a,&q,e));return sticky(p,b,a.status,1,e);
}
lie_status lie_qcol_finish(lie_cuda_qwen_collective *p,lie_error *e) {
    const lie_cuda_qwen_global_weights *w=lie_cuda_qwen_weights_global(p->weights);if(!w)return LIE_INVALID;
    for(unsigned role=0;role<2;++role) {lie_qcol_batch *b=p->batch+role;if(!b->rows)continue;
        uint32_t project=p->serial_resources?p->serial_logits:(!role || b->ends_count);
        TRY(finish_batch(p,b,&w->mixer,&w->head,project,e));p->head_rows[role]=project?(role?b->ends_count:b->rows):0;
    }
    if(p->batch[0].rows && p->batch[1].rows)TRY(sticky(p,p->batch,guard(p->batch+1),1,e));
    if(p->serial_resources)p->serial_finished=1;
    return LIE_OK;
}
static lie_status mtp_compute(lie_cuda_qwen_collective *p,lie_qcol_batch *b,uint32_t last_only,uint32_t logits,uint32_t *submitted,lie_error *e) {
    if(!b || !b->mtp || !b->b.layout || b->b.stream!=p->stream || !b->rows || b->rows>b->b.layout->options.rows ||
       !b->count || b->count>p->options.slots || last_only>1 || logits>1 || b->pending_active || b->ends_count)
        return LIE_INVALID;
    uint32_t rows=0,seen=0;
    for(uint32_t i=0;i<b->count;++i) {lie_qcol_segment s=b->segments[i];
        if(s.slot>=p->options.slots || s.at!=rows || !s.rows || s.rows>b->rows-rows || (seen&(1u<<s.slot)) ||
           lie_qcol_mtp_first(p,b,s.slot)>p->capacities[s.slot] || s.rows>p->capacities[s.slot]-lie_qcol_mtp_first(p,b,s.slot))return LIE_INVALID;
        rows+=s.rows;seen|=1u<<s.slot;
    }
    if(rows!=b->rows || b->serial>1 || (b->serial && (b->b.layout->options.prefill || b->count!=1 ||
       p->mtp_ints.data || p->mtp_ptrs.data || p->mtp_caps.data)) ||
       (!b->b.layout->options.prefill && !b->serial && (!p->mtp_ints.data || !p->mtp_ptrs.data || !p->mtp_caps.data)))return LIE_INVALID;
    const lie_cuda_qwen_global_weights *g=lie_cuda_qwen_weights_global(p->weights);
    const lie_cuda_qwen_mtp_weights *m=lie_cuda_qwen_weights_mtp(p->weights);
    const lie_cuda_qwen_draft_weights *d=lie_cuda_qwen_weights_draft(p->weights);
    if(!g || !m)return LIE_INVALID;
    uint32_t projected_rows=last_only?(b->b.layout->options.prefill?1:b->count):b->rows;
    const lie_cuda_qwen_matrix *head=last_only && d?&d->head:&g->head;
    uint32_t vocab=last_only && d?head->layout.rows:p->c->vocab;
    if(logits && (!vocab || (uint64_t)projected_rows*vocab*2>tensor(b,LIE_QWB_LOGITS).bytes))return LIE_INVALID;
    lie_cuda_mtp_input_args input;
    TRY(lie_cuda_qwen_mtp_input_bind(p->weights,&b->b,b->rows,sub(b->flags[1],0,16),guard(b),&input,e));
    *submitted=1;
    input.fc[0].kernel_setup=input.fc[1].kernel_setup=p->kernel_setup;
    TRY(lie_cuda_mtp_input_enqueue(&input,e));TRY(sticky(p,b,input.add.status,1,e));
    TRY(readout(p,b,m->layer.hc,0,e));TRY(attention(p,b,&m->layer,e));TRY(readout(p,b,m->layer.hc+1,1,e));
    lie_cuda_moe_args moe;TRY(moe_args(p,b,b->rows,&m->layer,&moe,e));TRY(lie_cuda_moe_pairs_guard_enqueue(&moe,guard(b),e));
    TRY(sticky(p,b,sub(moe.plan.counts,8,4),1,e));b->pending=moe_pending(p,b,&moe,0);b->pending_active=1;++p->moe_launches;
    TRY(finish_batch(p,b,&m->mixer,&g->head,0,e));
    if(!logits)return LIE_OK;
    lie_cuda_span x=tensor(b,LIE_QWB_MIXED),xs=tensor(b,LIE_QWB_XS_MIXED);
    if(last_only && !b->b.layout->options.prefill) {
        if(b->count==1) {x=sub(x,(uint64_t)(b->rows-1)*p->c->hidden*2,(uint64_t)p->c->hidden*2);xs=sub(xs,(uint64_t)(b->rows-1)*(p->c->hidden/32)*4,(uint64_t)(p->c->hidden/32)*4);}
        else {
            /* Materialize both index_select results before reusing prefix
             * storage. H/NORMED are dead after the final mixer; STREAMS survive. */
            TRY(lie_qcol_select(x,tensor(b,LIE_QWB_H),tensor(b,LIE_QWB_LAST),b->count,p->c->hidden,p->stream,e));
            TRY(lie_qcol_select(xs,tensor(b,LIE_QWB_NORMED),tensor(b,LIE_QWB_LAST),b->count,p->c->hidden/16,p->stream,e));
            x=tensor(b,LIE_QWB_H);xs=tensor(b,LIE_QWB_NORMED);
        }
    }
    lie_cuda_qmm_args projection=mm(p,b,vocab,p->c->hidden,head,x,xs,tensor(b,LIE_QWB_LOGITS));projection.m=projected_rows;
    projection.output=sub(projection.output,0,(uint64_t)projected_rows*vocab*2);
    return lie_cuda_qmm_guarded_enqueue_summed(&projection,guard(b),e);
}
lie_status lie_qcol_mtp_compute(lie_cuda_qwen_collective *p,lie_qcol_batch *b,uint32_t last_only,uint32_t logits,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));uint32_t submitted=0;
    lie_status r=mtp_compute(p,b,last_only,logits,&submitted,e);
    if(r!=LIE_OK && submitted)p->phase=LIE_QCOL_FAILED;
    return r;
}
static lie_status commit_role(lie_cuda_qwen_collective *p,unsigned role,lie_error *e) {
    lie_qcol_batch *b=p->batch+role;
        for(uint32_t i=0;i<b->count;++i) {lie_qcol_segment s=b->segments[i];
            if(p->c->ple_count) {uint32_t wide=p->c->hidden*p->c->hc_streams;
                TRY(shift_one(p,b,s.slot,p->view.layout->state.linear_layers,sub(tensor(b,LIE_QWB_PLE_NROW),(uint64_t)s.at*wide*2,(uint64_t)s.rows*wide*2),s.rows,wide,(p->c->ple_kernel-1)*p->c->ngram_size,wide,e));}
            TRY(lie_qcol_fill(p->view.states[s.slot].pos,p->positions[s.slot]+(uint32_t)p->kept[s.slot],4,p->stream,e));
        }
    return LIE_OK;
}
lie_status lie_qcol_commit_prompt(lie_cuda_qwen_collective *p,lie_error *e) {
    if(p->prompt_committed)return LIE_INVALID;
    TRY(commit_role(p,1,e));TRY(lie_qcol_checkpoints_boundary(p,e));p->prompt_committed=1;return LIE_OK;
}
lie_status lie_qcol_commit(lie_cuda_qwen_collective *p,lie_error *e) {
    TRY(commit_role(p,0,e));return p->prompt_committed?LIE_OK:lie_qcol_commit_prompt(p,e);
}
