/* SPDX-License-Identifier: MIT */
/* Benchmark client policy only. All model/state/collective work lives in the
 * reusable C17 core. No numerical kernels or engine implementation here. */
static int run_collective_host_trial(const struct bench_options *o,const struct bench_plan *plan,
    lie_cuda_qwen_weights *weights,lie_io *io,lie_qwen_ple_pipeline *pipeline,lie_wake *notice,
    const int32_t *ids,uint32_t n,FILE *out,uint64_t load_ns,lie_cuda_memory *memory,const lie_memory_live_options *live_options,lie_cuda_qwen_collective **owner) {
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(lie_cuda_qwen_weights_catalogue(weights));
    lie_error error={0};lie_status r;int status=0;void *stream=NULL,*sample_host=NULL;
    lie_sampler *sampler=NULL;uint32_t pinned=0,device_sample=0;
    uint64_t setup=now_ns(),start=0,end=0,setup_ns=0,rounds=0,moes=0,mixed=0;
    uint32_t prompt[BENCH_USERS]={0},counts[BENCH_USERS]={0},done[BENCH_USERS]={0},positions[BENCH_USERS]={0},finish[BENCH_USERS]={0};
    uint32_t admitted[BENCH_USERS]={0},slot[BENCH_USERS]={0},limits[BENCH_USERS]={0},request_failed[BENCH_USERS]={0},user_for_slot[16];
    uint32_t memory_ends=0,peak_capacity=0;uint64_t peak_held=0;
    uint64_t end_ns[BENCH_USERS]={0};
    uint64_t sample_positions[BENCH_USERS]={0};
    int32_t next[BENCH_USERS]={0},*outputs=NULL;uint64_t *times=NULL,prefill_ns[BENCH_USERS]={0},pp_ns[BENCH_USERS]={0},tg_ns[BENCH_USERS]={0};
    lie_cuda_sampling_streams_sizes sampling_resources={0};lie_cuda_qwen_collective_status snapshot={0},initial={0};
    lie_cuda_qwen_collective_admission_status admission={0},initial_admission={0};
#define COLLECT(call,label) do {r=(call);if(r!=LIE_OK) {diagnostic(label,r,&error);status=3;goto done;} } while(0)
#define CUDA_COLLECT(call,label) do {cudaError_t ce_=(call);if(ce_!=cudaSuccess) {snprintf(error.message,sizeof(error.message),"%s",cudaGetErrorString(ce_));diagnostic(label,LIE_BACKEND_FAILED,&error);status=3;goto done;} } while(0)
    if(!*owner) {
        lie_cuda_qwen_collective_options admitted_options=plan->collective;
        /* The pure plan reports base model/state resources. Exact sampling
         * SDK storage is admitted at startup, within explicit runtime ceilings. */
        admitted_options.device_budget_bytes=admitted_options.pinned_budget_bytes=admitted_options.metadata_budget_bytes=o->budget;
        COLLECT(lie_cuda_qwen_collective_create_with_memory(weights,memory,io,pipeline,&admitted_options,live_options,owner,&error),"collective creation");
        if(!o->host_sampling) {
            lie_draft_sampling policies[16];
            for(uint32_t i=0;i<admitted_options.slots;++i)policies[i]=(lie_draft_sampling){o->sampling,0,1};
            COLLECT(lie_cuda_qwen_collective_sample_prepare(*owner,policies,admitted_options.slots,&error),"original main sampling admission");
        }
    }
    COLLECT(lie_cuda_qwen_collective_prompt_share(*owner,o->decode_share,&error),"collective prompt share");
    COLLECT(lie_cuda_qwen_collective_snapshot(*owner,&initial,&error),"collective counters");
    COLLECT(lie_cuda_qwen_collective_admission_snapshot(*owner,&initial_admission,&error),"initial admission counters");
    for(unsigned i=0;i<16;++i)user_for_slot[i]=UINT32_MAX;
    device_sample=!o->host_sampling;
    if(device_sample)COLLECT(lie_cuda_qwen_collective_sample_resources(*owner,&sampling_resources,&error),"original sampling resources");
    else {
        COLLECT(lie_cuda_memory_pin(memory,&stream,&error),"host comparison queue");pinned=1;
        size_t bytes;COLLECT(lie_sampler_plan(c->vocab,&o->sampling,&bytes,&error),"host sampler plan");
        COLLECT(lie_sampler_create(c->vocab,&o->sampling,bytes,&sampler,&error),"host comparison sampler");
        CUDA_COLLECT(cudaMallocHost(&sample_host,(size_t)o->users*c->vocab*2),"host comparison rows");
    }
    outputs=calloc((size_t)o->users*o->outputs,sizeof(*outputs));times=calloc((size_t)o->users*o->outputs,sizeof(*times));if(!outputs || !times) {status=3;goto done;}
    start=now_ns();setup_ns=start-setup;
    /* MultiDecoder.round calls _make_room once. Its _fill can then run
     * several standalone prompt passes and join the first decode in the
     * same logical round, unless a queued request asks it to yield. */
    uint32_t filling_round=0,held_request=0;
    for(uint32_t finished=0;finished<o->users;) {
        if(interrupted || now_ns()-start>(uint64_t)o->timeout*1000000000) {status=interrupted?130:124;goto done;}
        uint32_t active=0;
        if(!filling_round) {
            held_request=0;
            for(uint32_t i=0;i<o->users;++i)active+=admitted[i] && !done[i];
        }
        for(uint32_t i=0;!filling_round && i<o->users;++i)if(!done[i] && !admitted[i]) {
            if(!bench_user_arrived(o,i,counts[0],done[0]))break;
            if(active==plan->collective.slots)break;
            uint32_t accepted=0;COLLECT(lie_cuda_qwen_collective_admit(*owner,n,o->outputs,slot+i,limits+i,&accepted,&error),"collective request admission");
            if(!accepted){held_request=1;break;}
            ++active;admitted[i]=1;user_for_slot[slot[i]]=i;
        }
        if(!filling_round)COLLECT(lie_cuda_qwen_collective_make_room(*owner,&error),"collective round room");
        COLLECT(lie_cuda_qwen_collective_admission_snapshot(*owner,&admission,&error),"collective admission progress");
        if(admission.policy.gate.held_bytes>peak_held)peak_held=admission.policy.gate.held_bytes;
        for(uint32_t i=0;i<o->users;++i)if(admitted[i] && !done[i]) {
            if(admission.capacities[slot[i]]>peak_capacity)peak_capacity=admission.capacities[slot[i]];
            if(admission.ended_mask&(1u<<slot[i])) {
                done[i]=request_failed[i]=1;finish[i]=3;end_ns[i]=now_ns()-start;++finished;++memory_ends;
                COLLECT(lie_cuda_qwen_collective_reset(*owner,slot[i],&error),"memory-pressure request retirement");
            }
        }
        if(finished==o->users)break;
        lie_cuda_qwen_collective_window windows[BENCH_USERS];uint32_t wn=0,role_rows[2]={0},slot_row[BENCH_USERS],slot_role[BENCH_USERS];
        uint32_t live_slots[BENCH_USERS],live_n=0;
        COLLECT(lie_cuda_qwen_collective_decode_select(*owner,live_slots,BENCH_USERS,&live_n,&error),"original decode selection");
        for(uint32_t j=0;j<live_n;++j) {
            uint32_t i=user_for_slot[live_slots[j]];if(i>=o->users || !admitted[i] || done[i] || prompt[i]!=n) {status=3;goto done;}
            slot_row[i]=role_rows[0]++;slot_role[i]=0;windows[wn++]=(lie_cuda_qwen_collective_window){slot[i],0,1,1,next+i};
        }
        lie_prompt_policy_piece pieces[BENCH_USERS];uint32_t pieces_n=0;
        COLLECT(lie_cuda_qwen_collective_prompt_select(*owner,pieces,BENCH_USERS,&pieces_n,&error),"original prompt selection");
        for(uint32_t j=0;j<pieces_n;++j) {
            lie_prompt_policy_piece piece=pieces[j];uint32_t i=user_for_slot[piece.slot];
            if(i>=o->users || !admitted[i] || done[i] || piece.start!=prompt[i]) {status=3;goto done;}
            slot_role[i]=1;slot_row[i]=role_rows[1];role_rows[1]+=piece.logits;
            windows[wn++]=(lie_cuda_qwen_collective_window){piece.slot,1,piece.rows,piece.logits,ids+piece.start};
        }
        if(!wn) {
            /* The original round can return with no live window while the
             * memory gate holds an admitted stream, but not for a lone NoRoom. */
            uint32_t owned=0;for(uint32_t i=0;i<o->users;++i)owned+=admitted[i] && !done[i];
            if(!owned) {fputs("Collective admission has no live stream\n",stderr);status=3;goto done;}
            filling_round=0;
            struct pollfd fd={lie_wake_fd(notice,LIE_WAKE_NOTICE),POLLIN,0};
            if(wait_for(&fd,1,100)<0) {status=3;goto done;}
            lie_wake_events events;COLLECT(lie_wake_drain(notice,&events,&error),"collective idle admission wake");
            continue;
        }
        lie_prompt_policy_piece forecast[BENCH_USERS];
        lie_cuda_qwen_collective_window future[BENCH_USERS];uint32_t fn=0;
        COLLECT(lie_cuda_qwen_collective_prompt_forecast(*owner,forecast,BENCH_USERS,&fn,&error),"original prompt read-ahead forecast");
        for(uint32_t j=0;j<fn;++j) {
            lie_prompt_policy_piece piece=forecast[j];
            future[j]=(lie_cuda_qwen_collective_window){piece.slot,1,piece.rows,piece.logits,ids+piece.start};
        }
        uint64_t round_start=now_ns();
        if(!role_rows[0] && fn)
            COLLECT(lie_cuda_qwen_collective_prompt_read_ahead(*owner,windows,wn,future,fn,&error),"original prompt-only read-ahead before staging");
        for(;;) {
            uint32_t staging_ready=0;
            COLLECT(lie_cuda_qwen_collective_stage_ready(*owner,(role_rows[0]?1u:0u)|(role_rows[1]?2u:0u),&staging_ready,&error),"collective pinned staging frontier");
            if(staging_ready)break;
            if(interrupted || now_ns()-start>(uint64_t)o->timeout*1000000000){status=interrupted?130:124;goto done;}
            struct pollfd fds[2]={{lie_wake_fd(notice,LIE_WAKE_NOTICE),POLLIN,0},{lie_cuda_qwen_collective_fd(*owner),POLLIN,0}};
            if(wait_for(fds,2,10)<0){status=3;goto done;}
            lie_wake_events events;COLLECT(lie_wake_drain(notice,&events,&error),"collective staging wake");
        }
        COLLECT(lie_cuda_qwen_collective_begin_prefetched(*owner,windows,wn,future,fn,&error),"collective begin with original read-ahead");
        lie_cuda_qwen_collective_prompt_failure prompt_failure={0};
        for(;;) {
            COLLECT(lie_cuda_qwen_collective_step(*owner,&error),"collective forward");COLLECT(lie_cuda_qwen_collective_snapshot(*owner,&snapshot,&error),"collective progress");
            if(snapshot.phase==LIE_QCOL_READY || snapshot.phase==LIE_QCOL_IDLE) {
                COLLECT(lie_cuda_qwen_collective_prompt_failure_snapshot(*owner,&prompt_failure,&error),"collective prompt failure status");
                if(snapshot.phase==LIE_QCOL_READY || prompt_failure.failed_prompt_mask)break;
            }
            if(interrupted || now_ns()-start>(uint64_t)o->timeout*1000000000) {status=interrupted?130:124;goto done;}
            if(snapshot.phase==LIE_QCOL_IO || snapshot.phase==LIE_QCOL_DEVICE ||
               snapshot.phase==LIE_QCOL_PROMPT_CANCEL || snapshot.phase==LIE_QCOL_PROMPT_DRAIN) {
                struct pollfd fds[2]={{lie_wake_fd(notice,LIE_WAKE_NOTICE),POLLIN,0},{lie_cuda_qwen_collective_fd(*owner),POLLIN,0}};
                if(wait_for(fds,2,10)<0) {status=3;goto done;}lie_wake_events events;COLLECT(lie_wake_drain(notice,&events,&error),"collective I/O wake");
            }
        }
        uint32_t failed_prompts=prompt_failure.failed_prompt_mask;
        if(failed_prompts) {
            uint32_t selected_mask=0;
            for(uint32_t j=0;j<pieces_n;++j)selected_mask|=1u<<pieces[j].slot;
            if(failed_prompts!=selected_mask){status=3;goto done;}
            for(uint32_t j=0;j<pieces_n;++j) {
                uint32_t i=user_for_slot[pieces[j].slot];
                if(!(failed_prompts&(1u<<pieces[j].slot)) || i>=o->users || done[i]){status=3;goto done;}
                done[i]=request_failed[i]=1;finish[i]=3;end_ns[i]=now_ns()-start;++finished;
            }
            pieces_n=0;role_rows[1]=0;
            if(snapshot.phase==LIE_QCOL_IDLE) {
                for(uint32_t i=0;i<o->users;++i)if(admitted[i] && (failed_prompts&(1u<<slot[i])))
                    COLLECT(lie_cuda_qwen_collective_reset(*owner,slot[i],&error),"failed prompt State retirement");
                lie_prompt_policy_piece remaining[BENCH_USERS];uint32_t remaining_n=0,waiting=0;
                COLLECT(lie_cuda_qwen_collective_prompt_select(*owner,remaining,BENCH_USERS,&remaining_n,&error),"remaining original prompt selection");
                for(uint32_t i=0;i<o->users;++i)waiting+=bench_user_arrived(o,i,counts[0],done[0]) && !done[i] && !admitted[i];
                COLLECT(lie_prompt_policy_fill_continue(0,remaining_n,0,waiting,held_request,&filling_round,&error),"failed prompt fill continuation");
                continue;
            }
        }
        uint64_t forward_end=now_ns();uint32_t sample_slots[BENCH_USERS],sn=0;
        for(uint32_t j=0;j<wn;++j) {lie_cuda_qwen_collective_window w=windows[j];uint32_t i=user_for_slot[w.slot];
            if(w.prefill && (failed_prompts&(1u<<w.slot)))continue;
            if(w.prefill) {prompt[i]+=w.rows;pp_ns[i]+=forward_end-round_start;}else tg_ns[i]+=forward_end-round_start;
            if(!w.logits)continue;
            sample_slots[sn++]=i;
            COLLECT(lie_cuda_qwen_collective_logit_position(*owner,slot_role[i],slot_row[i],sample_positions+i,&error),"absolute sampling position");
            lie_cuda_span logits={(char *)snapshot.logits[slot_role[i]].data+(uint64_t)slot_row[i]*c->vocab*2,(uint64_t)c->vocab*2};
            if(!device_sample)CUDA_COLLECT(cudaMemcpyAsync((uint16_t *)sample_host+(size_t)i*c->vocab,logits.data,(size_t)c->vocab*2,cudaMemcpyDeviceToHost,stream),"host comparison row");
        }
        int32_t sampled_tokens[BENCH_USERS];
        if(device_sample) {
            COLLECT(lie_cuda_qwen_collective_sample_begin(*owner,&error),"original decode sampling");
            for(;;) {
                COLLECT(lie_cuda_qwen_collective_snapshot(*owner,&snapshot,&error),"original sampling progress");
                if(snapshot.phase==LIE_QCOL_SAMPLED)break;
                COLLECT(lie_cuda_qwen_collective_step(*owner,&error),"original sampling step");
                if(interrupted || now_ns()-start>(uint64_t)o->timeout*1000000000) {status=interrupted?130:124;goto done;}
                struct pollfd fd={lie_cuda_qwen_collective_fd(*owner),POLLIN,0};if(wait_for(&fd,1,10)<0) {status=3;goto done;}
            }
        }
        /* Acceptance's actual frontier also covers preceding sampling DMA on
         * this same queue. Publication waits for both, with no extra stream. */
        COLLECT(lie_cuda_qwen_collective_accept(*owner,&error),"collective acceptance");
        do {COLLECT(lie_cuda_qwen_collective_step(*owner,&error),"collective commit");COLLECT(lie_cuda_qwen_collective_snapshot(*owner,&snapshot,&error),"commit progress");
            if(snapshot.phase!=LIE_QCOL_IDLE) {
                if(interrupted || now_ns()-start>(uint64_t)o->timeout*1000000000) {status=interrupted?130:124;goto done;}
                struct pollfd fd={lie_cuda_qwen_collective_fd(*owner),POLLIN,0};if(wait_for(&fd,1,10)<0) {status=3;goto done;}
            }
        } while(snapshot.phase!=LIE_QCOL_IDLE);
        if(device_sample) {
            /* MultiDecoder.round consumes and emits decode samples before
             * _timed, then _joined samples prompt endings. Preserve that
             * boundary even when both roles shared the same forward. */
            const lie_cuda_qwen_collective_sample *picks;uint32_t picked;
            COLLECT(lie_cuda_qwen_collective_sample_get(*owner,&picks,&picked,&error),"completed decode sampling");
            if(picked!=role_rows[0]){status=3;goto done;}
            uint32_t seen=0;
            for(uint32_t j=0;j<picked;++j) {
                if(picks[j].slot>=plan->collective.slots){status=3;goto done;}
                uint32_t i=user_for_slot[picks[j].slot];
                if(i>=o->users || slot_role[i]!=0 || (seen&(1u<<i)) || picks[j].token<0 ||
                   (uint32_t)picks[j].token>=c->vocab || picks[j].position!=sample_positions[i]){status=3;goto done;}
                seen|=1u<<i;sampled_tokens[i]=picks[j].token;
            }
        }
        uint32_t pending_reset[BENCH_USERS]={0};
        for(uint32_t role=0;role<2;++role) {
            if(role && device_sample) {
                COLLECT(lie_cuda_qwen_collective_sample_join_begin(*owner,&error),"original prompt sampling");
                for(;;) {
                    COLLECT(lie_cuda_qwen_collective_snapshot(*owner,&snapshot,&error),"prompt sampling progress");
                    if(snapshot.phase==LIE_QCOL_IDLE)break;
                    COLLECT(lie_cuda_qwen_collective_step(*owner,&error),"prompt sampling step");
                    if(interrupted || now_ns()-start>(uint64_t)o->timeout*1000000000) {status=interrupted?130:124;goto done;}
                    struct pollfd fd={lie_cuda_qwen_collective_fd(*owner),POLLIN,0};if(wait_for(&fd,1,10)<0) {status=3;goto done;}
                }
                const lie_cuda_qwen_collective_sample *picks;uint32_t picked;
                COLLECT(lie_cuda_qwen_collective_sample_get(*owner,&picks,&picked,&error),"completed original sampling");
                if(picked!=sn){status=3;goto done;}
                uint32_t seen=0;
                for(uint32_t j=0;j<picked;++j) {
                    if(picks[j].slot>=plan->collective.slots){status=3;goto done;}
                    uint32_t i=user_for_slot[picks[j].slot];
                    if(i>=o->users || (seen&(1u<<i)) || picks[j].token<0 || (uint32_t)picks[j].token>=c->vocab ||
                       picks[j].position!=sample_positions[i] || (slot_role[i]==0 && sampled_tokens[i]!=picks[j].token)){status=3;goto done;}
                    seen|=1u<<i;sampled_tokens[i]=picks[j].token;
                }
            }
            uint64_t published=now_ns()-start;
            for(uint32_t j=0;j<sn;++j) {uint32_t i=sample_slots[j];int32_t token;
                if(slot_role[i]!=role)continue;
                if(device_sample)token=sampled_tokens[i];
                else COLLECT(lie_sampler_bf16(sampler,(uint16_t *)sample_host+(size_t)i*c->vocab,c->vocab,sample_positions[i],&token,&error),"host sampling");
                if(!counts[i])prefill_ns[i]=published;
                uint32_t eos=0;
                if(!o->ignore_eos)for(uint32_t k=0;k<c->eos_count;++k)eos|=token==(int32_t)c->eos[k];
                /* Stream.take appends and emits the terminal EOS before it
                 * marks the request done. Retire its slot after _joined. */
                outputs[(size_t)i*o->outputs+counts[i]]=token;
                times[(size_t)i*o->outputs+counts[i]]=published;
                next[i]=token;++counts[i];
                positions[i]=snapshot.positions[slot[i]];
                if(counts[i]==limits[i] || eos) {done[i]=1;finish[i]=eos?1:2;end_ns[i]=published;++finished;pending_reset[i]=1;}
            }
            if(!role && role_rows[0])COLLECT(lie_cuda_qwen_collective_prompt_timed(*owner,now_ns()-round_start,&error),"original decode/mixed round timing");
        }
        for(uint32_t i=0;i<o->users;++i)if(pending_reset[i])COLLECT(lie_cuda_qwen_collective_reset(*owner,slot[i],&error),"completed slot retirement");
        for(uint32_t i=0;i<o->users;++i)if(admitted[i] && (failed_prompts&(1u<<slot[i])))
            COLLECT(lie_cuda_qwen_collective_reset(*owner,slot[i],&error),"failed prompt State retirement");
        uint32_t waiting=0,ready_slots[BENCH_USERS],joined_live=0;
        for(uint32_t i=0;i<o->users;++i)waiting+=bench_user_arrived(o,i,counts[0],done[0]) && !done[i] && !admitted[i];
        COLLECT(lie_cuda_qwen_collective_decode_select(*owner,ready_slots,BENCH_USERS,&joined_live,&error),"joined live selection");
        COLLECT(lie_prompt_policy_fill_continue(live_n!=0,pieces_n,joined_live!=0,
            waiting,held_request,&filling_round,&error),"original prompt-fill continuation");
    }
    if(memory_ends)status=3;
    end=now_ns();rounds=snapshot.rounds-initial.rounds;moes=snapshot.moe_launches-initial.moe_launches;mixed=snapshot.mixed_layers-initial.mixed_layers;
    COLLECT(lie_cuda_qwen_collective_admission_snapshot(*owner,&admission,&error),"final admission counters");
done:
    if(!end)end=now_ns();
    if(stream && cudaStreamSynchronize(stream)!=cudaSuccess)return 4;
    if(sample_host && cudaFreeHost(sample_host)!=cudaSuccess)return 4;
    if(pinned && lie_cuda_memory_unpin(memory,&error)!=LIE_OK)return 4;
    lie_sampler_destroy(&sampler);
    if(!o->resident) {fputs("{\"event\":\"input\",\"ids\":[",out);for(uint32_t i=0;i<n;++i)fprintf(out,"%s%d",i?",":"",ids[i]);fputs("]}\n",out);}
    fprintf(out,"{\"event\":\"run\",\"status\":%d,\"mode\":\"ar\",\"gdn_flow\":\"collective\",\"sampling_backend\":\"%s\",\"prefill_logits\":\"last\",\"seed\":%"PRIu64",\"temperature\":%.17g,\"top_k\":%u,\"top_p\":%.17g,\"ignore_eos\":%s,\"setup_ns\":%"PRIu64",\"generation_ns\":%"PRIu64",\"collective_rounds\":%"PRIu64",\"mixed_layers\":%"PRIu64",\"moe_launches\":%"PRIu64,status,device_sample?"device":"host",o->sampling.seed,o->sampling.temperature,o->sampling.top_k,o->sampling.top_p,o->ignore_eos?"true":"false",setup_ns,start?end-start:0,rounds,mixed,moes);
    if(o->resident)fprintf(out,",\"retirement_ns\":%"PRIu64,now_ns()-end);else fprintf(out,",\"load_ns\":%"PRIu64,load_ns);
    fprintf(out,",\"prefill_schedule\":\"original-priority\",\"decode_share\":%.17g",o->decode_share);
    fprintf(out,",\"sampling_rule\":\"%s\",\"sampling_device_bytes\":%"PRIu64",\"sampling_pinned_bytes\":%"PRIu64",\"sampling_metadata_bytes\":%"PRIu64,device_sample?"original-streams":"host-comparison",sampling_resources.device_bytes,sampling_resources.pinned_bytes,sampling_resources.metadata_bytes);
    fputs(",\"sampling_position\":\"absolute-state-position\"",out);
    fprintf(out,",\"prefetch_schedule\":\"%s\"",o->ple_future?"original-selected-prompt":"none");
    fprintf(out,",\"admission\":{\"policy\":\"original-cache-policy\",\"room_bytes\":%"PRIu64",\"reserve_bytes\":%"PRIu64",\"held_bytes\":%"PRIu64",\"peak_held_bytes\":%"PRIu64",\"waits\":%"PRIu64",\"ends\":%"PRIu64",\"free_slots\":%u,\"peak_capacity\":%u}}\n",admission.policy.gate.room_bytes,admission.policy.gate.reserve_bytes,admission.policy.gate.held_bytes,peak_held,admission.policy.gate.waits-initial_admission.policy.gate.waits,admission.policy.gate.ends-initial_admission.policy.gate.ends,admission.policy.free_slots,peak_capacity);
    for(uint32_t i=0;i<o->users;++i) {
        uint64_t first=counts[i]?times[(size_t)i*o->outputs]:0,last=counts[i]?times[(size_t)i*o->outputs+counts[i]-1]:0;
        fprintf(out,"{\"event\":\"request\",\"request\":%u,\"prompt_tokens\":%u,\"outputs\":%u,\"position\":%u,\"finish\":%u,\"outcome\":%u,\"decode_windows\":%u,\"timing_scope\":\"shared-round-wall\",\"prefill_window_ns\":%"PRIu64",\"decode_window_ns\":%"PRIu64",\"prefill_to_sample_ns\":%"PRIu64",\"ttft_ns\":%"PRIu64",\"last_output_ns\":%"PRIu64",\"end_ns\":%"PRIu64",\"ids\":[",i,n,counts[i],positions[i],finish[i],request_failed[i] || (status && !done[i])?1:0,positions[i]>=n?positions[i]-n:0,pp_ns[i],tg_ns[i],prefill_ns[i],first,last,end_ns[i]);
        for(uint32_t j=0;j<counts[i];++j)fprintf(out,"%s%d",j?",":"",outputs[(size_t)i*o->outputs+j]);
        fputs("],\"token_ns\":[",out);for(uint32_t j=0;j<counts[i];++j)fprintf(out,"%s%"PRIu64,j?",":"",times[(size_t)i*o->outputs+j]);fputs("]}\n",out);
    }
    free(outputs);free(times);if(fflush(out))status=3;return status;
#undef COLLECT
#undef CUDA_COLLECT
}
