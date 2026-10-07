/* SPDX-License-Identifier: MIT */
/* Actual initial candidate owner; explicit completed packets, inert GPU. */
static void initial_packet_controls(uint32_t traces) {
    lie_error e={0};
    for(uint32_t kind=0;kind<8;++kind) {
        uint32_t vocabulary=kind>=5?79591:37,mapped=kind==1 || kind==3 || kind==4 || kind==5 || kind==6;
        uint32_t physical=mapped?2*vocabulary+1:vocabulary;
        lie_draft_sampling s={.present=kind!=0,.options={UINT64_C(0xf123456789abcdef)+kind,kind==1 || kind==6?0:kind==2?.6:1,.8,kind==3?3:kind==4?50:kind==7?50:0},.min_p=kind==3?.1:0};
        lie_draft_sampling sampling[]={s,s};uint32_t *map=mapped?calloc(vocabulary,4):NULL;
        if(mapped){assert(map);for(uint32_t i=0;i<vocabulary;++i)map[i]=2*(vocabulary-1-i)+1;}
        lie_cuda_draft_packet_options o={1,sizeof(o),{1,sizeof(lie_draft_sampler_options),vocabulary,physical,2,sampling,map,SIZE_MAX},UINT64_MAX,UINT64_MAX,UINT64_MAX};
        lie_cuda_memory *m=memory();lie_cuda_draft_packet *p=NULL;require(lie_cuda_draft_initial_packet_create(m,&o,&p,&e),&e);
        assert(p->serial && p->sizes.max_rows==1);
        void *source=NULL,*guard=NULL;uint64_t bytes=(uint64_t)vocabulary*2;
        require(lie_cuda_memory_allocate(m,bytes,&source,&e),&e);require(lie_cuda_memory_allocate(m,4,&guard,&e),&e);
        uint32_t selected=0,slot=1;uint64_t position=8193+kind;lie_cuda_span input={source,bytes},flag={guard,4};
        unsigned queries=packet_queries,workers=streams,event_count=events,drains=syncs,allocations=main_heap_calls;
        packet_op_count=packet_reads=0;require(lie_cuda_draft_packet_submit(p,input,1,&selected,&slot,&position,1,flag,&e),&e);
        uint32_t greedy=!s.present || s.options.temperature<=0;
        const unsigned expected[]={LIE_PACKET_F32,9,greedy?10:6,greedy?LIE_PACKET_COLUMN_F32:LIE_PACKET_INDEX_F32,11,LIE_PACKET_STATUS,8};
        assert(packet_op_count==7 && !memcmp(packet_ops,expected,sizeof(expected)) && packet_reads==1);
        assert(packet_args.layout.k==(greedy?1:s.options.top_k?(s.options.top_k+8<vocabulary?s.options.top_k+8:vocabulary):vocabulary));
        assert(packet_args.layout.packet_bytes==(greedy?3:2*(uint64_t)packet_args.layout.k+1)*4);
        queued=0; /* explicit inert enclosing completion, BEFORE consumer */
        lie_draft_pick pick={-99,-99};assert(lie_cuda_draft_packet_sample_retired(p,&pick,2,&e)==LIE_INVALID && pick.token==-99);
        assert(lie_cuda_draft_packet_sample_retired(p,p->host.data,1,&e)==LIE_INVALID);
        require(lie_cuda_draft_packet_sample_retired(p,&pick,1,&e),&e);
        assert(pick.token>=0 && (uint32_t)pick.token<physical && !p->busy);
        assert(packet_queries==queries && streams==workers && events==event_count && syncs==drains && main_heap_calls==allocations);
        if(traces){printf("{\"case\":%u,\"vocabulary\":%u,\"physical_vocabulary\":%u,\"mapped\":%u,\"position\":%llu,\"present\":%u,\"seed\":%llu,\"temperature\":%.17g,\"top_k\":%u,\"top_p\":%.17g,\"min_p\":%.17g,\"k\":%u,\"packet\":[",kind,vocabulary,physical,mapped,(unsigned long long)position,s.present,(unsigned long long)s.options.seed,s.options.temperature,s.options.top_k,s.options.top_p,s.min_p,packet_args.layout.k);
            float *row=p->host.data;for(uint32_t j=0;j<packet_args.layout.packet_bytes/4;++j)printf("%s%.9g",j?",":"",row[j]);
            printf("],\"operations\":[");for(uint32_t j=0;j<packet_op_count;++j)printf("%s%u",j?",":"",packet_ops[j]);
            printf("],\"token\":%d,\"probability\":%.17g}\n",pick.token,pick.probability);}
        require(lie_cuda_draft_packet_close_retired(&p,&e),&e);
        require(lie_cuda_memory_retire(m,(lie_cache_buffer){source,bytes},&e),&e);require(lie_cuda_memory_retire(m,(lie_cache_buffer){guard,4},&e),&e);clean(&m);free(map);
    }
    /* Every changed ordered frontier can fail after loan acquisition. Retain
     * a poisoned owner until caller-established checked retirement. */
    for(uint32_t failure=1;failure<=10;++failure) {
        lie_draft_sampling sampling[]={{{1234,1,.8,0},0,1}};
        uint32_t vocabulary=failure==10?79591:37;uint64_t bytes=(uint64_t)vocabulary*2;
        lie_cuda_draft_packet_options o={1,sizeof(o),{1,sizeof(lie_draft_sampler_options),vocabulary,vocabulary,1,sampling,NULL,SIZE_MAX},UINT64_MAX,UINT64_MAX,UINT64_MAX};
        lie_cuda_memory *m=memory();lie_cuda_draft_packet *p=NULL;require(lie_cuda_draft_initial_packet_create(m,&o,&p,&e),&e);
        void *source=NULL,*guard=NULL;require(lie_cuda_memory_allocate(m,bytes,&source,&e),&e);require(lie_cuda_memory_allocate(m,4,&guard,&e),&e);
        uint32_t selected=0,slot=0;uint64_t position=1234;packet_op_count=packet_reads=0;packet_fail=failure<=7?failure:0;
        draft_status_fault=failure==8;packet_bad_column=failure==9;packet_sdk_fail=failure==10;
        lie_status r=lie_cuda_draft_packet_submit(p,(lie_cuda_span){source,bytes},1,&selected,&slot,&position,1,(lie_cuda_span){guard,4},&e);
        if(failure<=7){assert(r==LIE_BACKEND_FAILED && p->failed && p->busy && packet_op_count==failure);}
        else if(failure==10){assert(r==LIE_INVALID && !packet_op_count && !p->busy && !p->failed);}
        else {require(r,&e);queued=0; /* inert enclosing completion */lie_draft_pick pick={-99,-99};assert(lie_cuda_draft_packet_sample_retired(p,&pick,1,&e)==LIE_BACKEND_FAILED && pick.token==-99 && p->failed);}
        packet_fail=draft_status_fault=packet_bad_column=packet_sdk_fail=0;
        assert(cudaStreamSynchronize(compute_stream)==cudaSuccess); /* THIS queue fault retirement */
        require(lie_cuda_draft_packet_close_retired(&p,&e),&e);
        require(lie_cuda_memory_retire(m,(lie_cache_buffer){source,bytes},&e),&e);require(lie_cuda_memory_retire(m,(lie_cache_buffer){guard,4},&e),&e);clean(&m);
    }
    if(!traces)puts("Original initial packets: eight greedy/full-vocabulary/top-k/mapped controls, LSE-before-selection, one readback, no hot allocation/query/event/worker and retained failures PASS (HOST ONLY; NO GPU MATH)");
}
