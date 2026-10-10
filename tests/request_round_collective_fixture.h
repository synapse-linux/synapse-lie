/* SPDX-License-Identifier: MIT */
/* Actual C17 request/verification/MTP/sampling control with inert GPU math. */
typedef struct {lie_cuda_qwen_collective *p;lie_stream *stream;uint32_t slot,emits,captures,advances,stop,grammar_error,capture_error;} request_fixture;
static uint32_t request_trace[64],request_trace_n;
static void request_event(uint32_t value){assert(request_trace_n<64);request_trace[request_trace_n++]=value;}
static int request_emit(void *v,const int32_t *ids,uint32_t rows){request_fixture *f=v;lie_error e={0};
    assert(rows && ids);++f->emits;request_event(300+f->slot);
    if(f->p->request_retained){assert(f->p->request_status.phase==LIE_QREQUEST_EMIT && f->p->phase==LIE_QCOL_IDLE);
        assert(lie_cuda_qwen_collective_reset(f->p,f->slot,&e)==LIE_INVALID);assert(lie_stream_close(&f->stream,&e)==LIE_INVALID);}
    return f->stop;
}
static lie_status request_capture(void *v,lie_cuda_span logits,const int32_t *tokens,const uint64_t *positions,uint32_t rows,lie_error *e){request_fixture *f=v;(void)e;
    assert(f->p->phase==LIE_QCOL_SAMPLED && rows && tokens && positions && inside(logits.data,logits.bytes));
    assert(positions[0]==(uint64_t)f->p->positions[f->slot]+1 && logits.bytes==(uint64_t)rows*cfg.vocab*2);
    lie_stream_status s;require(lie_stream_snapshot(f->stream,&s,e),e);assert(s.outputs==1 && !s.committed);
    ++f->captures;request_event(100+f->slot);return f->capture_error?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_status request_advance(void *v,const int32_t *tokens,uint32_t rows,lie_error *e){request_fixture *f=v;(void)e;
    assert(f->p->phase==LIE_QCOL_IDLE && f->p->verify_valid && rows && tokens);
    lie_stream_status s;require(lie_stream_snapshot(f->stream,&s,e),e);assert(s.outputs==1 && s.committed==rows && s.stats.rounds==1);
    ++f->advances;request_event(200+f->slot);return f->grammar_error?LIE_INVALID:LIE_OK;
}
static void request_round_controls(unsigned traces){lie_error e={0};
    for(uint32_t kind=0;kind<6;++kind){lie_cuda_memory *m=memory();lie_cuda_qwen_collective *p=NULL;
        lie_cuda_qwen_collective_options o={2,sizeof(o),2,6,512,16391,8,UINT64_MAX,UINT64_MAX,UINT64_MAX};
        require(lie_cuda_qwen_collective_create((lie_cuda_qwen_weights *)(uintptr_t)1,m,(lie_io *)(uintptr_t)1,(lie_qwen_ple_pipeline *)(uintptr_t)1,&o,&p,&e),&e);
        lie_draft_sampling policies[2]={{{3,0,1,0},0,1},{{5,0,1,0},0,1}};
        require(lie_cuda_qwen_collective_sample_prepare(p,policies,2,&e),&e);require(lie_cuda_qwen_collective_draft_prepare(p,policies,2,&e),&e);main_sampling=p->sampler;
        uint32_t a=admit(p,3,9),b=admit(p,2,5);int32_t ai[]={10,11,12},bi[]={20,21};
        lie_cuda_qwen_collective_window prompts[]={{a,1,3,1,ai},{b,1,2,1,bi}};round_trip(p,prompts,2);
        request_fixture fixtures[]={{.p=p,.slot=a},{.p=p,.slot=b}};
        for(uint32_t i=0;i<2;++i){lie_stream_options opts={1,sizeof(opts),i?2:3,i?5:9,6,cfg.vocab,kind!=4,i?0:1,i?bi:ai,request_emit,fixtures+i,SIZE_MAX};
            require(lie_stream_create(&opts,&fixtures[i].stream,&e),&e);require(lie_stream_start(fixtures[i].stream,10,&e),&e);
            int32_t first=(int32_t)cfg.vocab-1;require(lie_stream_take(fixtures[i].stream,&first,1,NULL,0,20,&e),&e);
            int32_t proposals[]={first,first};if(kind!=4)require(lie_stream_propose(fixtures[i].stream,proposals,i?1:2,&e),&e);}
        const int32_t *ids[2];uint32_t rows[2];lie_cuda_qwen_collective_window windows[2];
        for(uint32_t i=0;i<2;++i){require(lie_stream_window(fixtures[i].stream,ids+i,rows+i,&e),&e);windows[i]=(lie_cuda_qwen_collective_window){fixtures[i].slot,0,rows[i],1,ids[i]};}
        require(lie_cuda_qwen_collective_begin(p,windows,2,&e),&e);advance(p,LIE_QCOL_READY);require(lie_cuda_qwen_collective_sample_begin(p,&e),&e);advance(p,LIE_QCOL_SAMPLED);
        fixtures[0].grammar_error=kind==1;fixtures[0].stop=kind==2;fixtures[0].capture_error=kind==5;
        uint32_t saved_eos=cfg.eos[0];if(kind==3)cfg.eos[0]=cfg.vocab-1;
        lie_cuda_qwen_request requests[2];for(uint32_t i=0;i<2;++i)requests[i]=(lie_cuda_qwen_request){fixtures[i].slot,fixtures[i].stream,request_capture,request_advance,fixtures+i,0,NULL};
        int32_t draft_inputs[2][7];uint32_t draft_slots[2],draft_counts[2],draft_n=0;
        request_trace_n=0;unsigned queries=packet_queries,workers=streams,event_count=events,drains=syncs;verify_owner=p;
        if(kind==5){assert(lie_cuda_qwen_requests_begin(p,requests,2,.6,&e)==LIE_BACKEND_FAILED && p->phase==LIE_QCOL_FAILED);
            assert(p->positions[a]==3 && p->positions[b]==2 && fixtures[0].emits==1 && fixtures[1].emits==1 && p->request_retained);
            assert(lie_stream_close(&fixtures[0].stream,&e)==LIE_INVALID);}
        else {require(lie_cuda_qwen_requests_begin(p,requests,2,.6,&e),&e);assert(p->phase==LIE_QCOL_IDLE && p->queued_gdn_active && p->decode_published && p->positions[a]==3+(uint32_t)p->kept[a]);
            assert(request_trace_n==2 && request_trace[0]==100+a && request_trace[1]==100+b);wait_gpu=1;uint32_t ready=99;draft_owner=p;mtp_active=&p->mtp;
            for(uint32_t step=0;step<128;++step){if(p->phase==LIE_QCOL_DRAFT_STAGE){packet_op_count=packet_reads=draft_source_count=mtp_mm_count=0;mtp_norms=mtp_adds=mtp_readouts=mtp_f32=mtp_selections=0;watched_stage=p->mtp.b.staged_event;
                    const lie_draft_chain_window *cw;uint32_t cn;require(lie_draft_chain_next(p->draft_chain,&cw,&cn,&e),&e);
                    if(cn && cw[0].source==LIE_DRAFT_MAIN_STREAMS && !draft_n)for(uint32_t j=0;j<cn;++j){assert(cw[j].rows<=7 && draft_n<2);draft_slots[draft_n]=cw[j].slot;draft_counts[draft_n]=cw[j].rows;memcpy(draft_inputs[draft_n++],cw[j].tokens,(size_t)cw[j].rows*4);}}
                require(lie_cuda_qwen_requests_step(p,500,&ready,&e),&e);if(ready)break;
                assert(fixtures[0].emits==1 && fixtures[1].emits==1);
                if(p->phase==LIE_QCOL_IDLE && p->request_retained)assert(lie_cuda_qwen_collective_make_room(p,&e)==LIE_INVALID);}
            assert(ready && p->phase==LIE_QCOL_IDLE && !p->request_retained && packet_queries==queries && streams==workers && events==event_count && syncs==drains);
            lie_cuda_qwen_request_status status;require(lie_cuda_qwen_requests_snapshot(p,&status,&e),&e);assert(status.phase==LIE_QREQUEST_DONE && status.streams==2);
            for(uint32_t i=0;i<2;++i){lie_stream_status s;require(lie_stream_snapshot(fixtures[i].stream,&s,&e),&e);
                assert(s.committed==p->verified[i].kept && s.stats.rounds==1 && s.stats.drafted==rows[i]-1 && fixtures[i].captures==1 && fixtures[i].advances==1);
                if(kind==1 && !i){assert(s.done && s.error && s.outputs==1 && fixtures[i].emits==1 && (status.error_mask&(1u<<a)));}
                else {assert(s.outputs==1+p->verified[i].kept && fixtures[i].emits==2);if(kind==2 && !i)assert(s.done);if(kind==3 && !i)assert(s.done && p->verified[i].kept==1);}
                if(kind==4)assert(!s.proposals);}
            assert(request_trace[2]==200+a && request_trace[3]==200+b);
            for(uint32_t i=0;i<2;++i){lie_stream_status s;require(lie_stream_snapshot(fixtures[i].stream,&s,&e),&e);
                if(s.proposals && !s.done)assert(!memcmp(p->draft_keep+(size_t)fixtures[i].slot*7,p->verified[i].tokens,(size_t)p->verified[i].kept*4));}
        }
        if(traces){printf("{\"case\":%u,\"vocabulary\":%u,\"trace\":[",kind,cfg.vocab);for(uint32_t j=0;j<request_trace_n;++j)printf("%s%u",j?",":"",request_trace[j]);printf("],\"draft_inputs\":[");
            for(uint32_t j=0;j<draft_n;++j){printf("%s{\"slot\":%u,\"tokens\":",j?",":"",draft_slots[j]);print_ids(draft_inputs[j],draft_counts[j]);printf("}");}printf("],\"streams\":[");
            for(uint32_t j=0;j<2;++j){lie_stream_status s;const int32_t *v;uint32_t vn;require(lie_stream_snapshot(fixtures[j].stream,&s,&e),&e);
                printf("%s{\"slot\":%u,\"window\":",j?",":"",fixtures[j].slot);print_ids(ids[j],rows[j]);printf(",\"out\":");require(lie_stream_outputs(fixtures[j].stream,&v,&vn,&e),&e);print_ids(v,vn);
                printf(",\"committed\":");require(lie_stream_committed(fixtures[j].stream,&v,&vn,&e),&e);print_ids(v,vn);
                printf(",\"position\":%u,\"done\":%u,\"error\":%u,\"rounds\":%llu,\"drafted\":%llu,\"accepted\":%llu,\"min_rows\":%u,\"emits\":%u}",p->positions[fixtures[j].slot],s.done,s.error,(unsigned long long)s.stats.rounds,(unsigned long long)s.stats.drafted,(unsigned long long)s.stats.accepted,s.stats.min_rows,fixtures[j].emits);
            }puts("]}");}
        cfg.eos[0]=saved_eos;main_sampling=NULL;verify_owner=NULL;draft_owner=NULL;mtp_active=NULL;watched_stage=NULL;
        require(lie_cuda_qwen_collective_close(&p,&e),&e);
        for(uint32_t i=0;i<2;++i)require(lie_stream_close(&fixtures[i].stream,&e),&e);
        clean(&m);
    }
    if(!traces)puts("Actual original request rounds: capture before checked commit, physical sampled MTP inputs, grammar isolation, draft-before-emission, AR/EOS/stop and retained failure retirement PASS (HOST ONLY; NO GPU MATH)");
}
