/* SPDX-License-Identifier: MIT */
/* Shared admission extracted from the qualified C17 Q2 client path. */
#include "lie/cuda_qwen4exp_admission.h"
#include "lie/cuda_memory_live.h"
#include "lie/cuda_reduce.h"
#include "lie/qwen4exp_memory_admission.h"
#include "cuda_qwen4exp_weights_internal.h"
#include "cuda_qwen4exp_decode_plan.h"
#if LIE_SPARK_Q8_SHARED_PAIR_PREFILL
#include "cuda_q8_shared_pair.h"
#endif
#include <cuda_runtime_api.h>
#include <stdio.h>
#if LIE_SPARK_NATIVE_F32_EXACT_BF16_DIAGNOSTIC
#include "cuda_native_f32_exact_internal.h"
#endif
#if LIE_SPARK_IQ2_FIXED2048_PREFILL
#include "cuda_spark_iq2_large_bound.h"
#endif
#if LIE_SPARK_Q2_FIXED2048_PREFILL
#include "cuda_spark_q2_native_params.h"
#endif
#define MIB UINT64_C(1048576)
static lie_status fail(lie_error *e,lie_status status,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return status;
}
static int account_bytes(uint64_t *total,uint64_t add) {
    if(add>UINT64_MAX-*total)return 0;
    *total+=add;return 1;
}
lie_status lie_cuda_qwen4exp_admit(const lie_qwen4exp_gguf *model,
    const lie_cuda_qwen4exp_admission_options *input,const char *reserve_gib,
    lie_cuda_qwen4exp_admission *out,lie_error *e) {
    const lie_qwen4exp_config *cfg=model?lie_qwen4exp_gguf_config(model):NULL;
    if(!cfg||!input||!out||!input->context||input->context>cfg->context_length||
       !input->chunk||input->chunk>65535u/11u||!input->sessions||input->sessions>16u||
       !input->io_workers||input->io_workers>64u||input->outputs>input->context||
       input->prompt_count>input->context||input->sampler_metadata_budget>UINT64_MAX-input->sampler_pinned_budget)
        return fail(e,LIE_INVALID,"Invalid shared Qwen4Exp admission geometry");
    lie_cuda_qwen4exp_admission_options o;
    lie_status s=lie_cuda_qwen4exp_policy_resolve(input,&o,e);
    if(s!=LIE_OK)return s;
    if (cfg->down_physical_width == cfg->expert_width) {
        if (o.chunk > 2048u)
            return fail(e, LIE_UNSUPPORTED, "Original Q4 CUDA prefill supports up to 2048 rows per chunk");
        /* Direct Q4_K/MXFP4 operators borrow raw GGUF views. Q2-only
         * route grouping and packed residency cannot supply these views. */
        o.expert_decode_grouped = 0u;
        o.shared_expert_fusion = 0u;
        o.packed_gate_up_prefill = 0u;
        o.packed_down_prefill = 0u;
        o.packed_expert_decode = 0u;
        o.packed_gate_up_kind = 0u;
    }
    const uint32_t prompt_count=o.prompt_count;
    lie_gguf_stats gguf_stats={0};
    s=lie_gguf_file_stats(lie_qwen4exp_gguf_file(model),&gguf_stats,e);
    if(s!=LIE_OK)return s;
    lie_memory_live_options live;s=lie_memory_live_options_parse(reserve_gib,&live,e);
    lie_memory_live_observation observation;lie_memory_live_result available;
    if(s==LIE_OK)s=lie_cuda_memory_available_observation(&live,&observation,&available,e);
    if(s!=LIE_OK)return s;
    uint64_t budget=o.memory_budget?o.memory_budget:available.available_bytes;
    uint64_t host_limit=budget;
    if(observation.host_known&&!observation.integrated) {
        s=lie_memory_live_host_staging(&live,observation.host_total_bytes,
            observation.host_available_bytes,&host_limit,e);
        if(s!=LIE_OK)return s;
    } else if(observation.host_known&&observation.host_available_bytes<host_limit) {
        host_limit=observation.host_available_bytes;
    }
    uint64_t host_budget=o.host_budget?o.host_budget:host_limit;
    if(!budget||budget>available.available_bytes||!host_budget||host_budget>host_limit) {
        return fail(e,LIE_RESOURCE_LIMIT,"Requested benchmark budget exceeds currently observed memory");
    }
    const uint64_t sampler_device=o.sampler_device_budget;
    const uint64_t sampler_pinned=o.sampler_pinned_budget;
    const uint64_t sampler_metadata=o.sampler_metadata_budget;
    if(budget<=sampler_device||host_budget<=sampler_pinned+sampler_metadata) {
        return fail(e,LIE_RESOURCE_LIMIT,"Insufficient observed memory for the requested session sampler");
    }
    const uint64_t total_budget=budget,total_host_budget=host_budget;
    budget-=sampler_device;host_budget-=sampler_pinned+sampler_metadata;
    /* Carry the resolved observed defaults into runtime creation too; the
     * runtime validates nonzero budgets independently of this plan. */
    o.memory_budget=budget;o.host_budget=host_budget;
    lie_cuda_qwen4exp_weights_options wo={.abi_version=LIE_CUDA_QWEN4EXP_WEIGHTS_ABI,
        .struct_bytes=sizeof(wo),.resident_budget_bytes=budget,
        .metadata_budget_bytes=host_budget,.fp8_prefill_budget_bytes=o.fp8_prefill_budget};
    wo.packed_resident=(o.packed_gate_up_prefill?(o.packed_expert_decode&1u):0u)|
        (o.packed_down_prefill?(o.packed_expert_decode&2u):0u);
    wo.packed_gate_up_kind=o.packed_gate_up_kind;
    wo.packed_dense_decode=o.packed_dense_decode;
    wo.packed_joint_decode=o.packed_dense_decode&&o.packed_joint_decode?
        ((o.gdn_projection_fusion&2u)?1u:0u)|
        ((o.qsa_projection_fusion&2u)?2u:0u):0u;
    lie_cuda_qwen4exp_weights_sizes wz;
    uint64_t gdn_charge=0;
    s=lie_cuda_qwen4exp_weights_plan_gdn(model,&wo,&wz,&gdn_charge,e);
    if(s!=LIE_OK)return s;
    uint64_t per_state_device=budget/o.sessions,per_state_host=host_budget/o.sessions;
    lie_cuda_qwen_state_options so={.capacity=o.context,.max_rows=o.chunk,
        .kv_bits=o.kv_bits,.device_budget_bytes=per_state_device,.pinned_budget_bytes=per_state_host};
    lie_cuda_qwen_state_sizes sz;s=lie_cuda_qwen4exp_state_plan(model,&so,0,&sz,e);
    if(s!=LIE_OK)return s;
    lie_direct_reader_sizes dr;s=lie_direct_reader_plan(&dr,e);
    if(s!=LIE_OK||wz.max_tensor_bytes>UINT64_MAX-dr.total_bytes-LIE_DIRECT_READ_ALIGN) {
        return s==LIE_OK?fail(e,LIE_RESOURCE_LIMIT,"Direct Reader budget overflows"):s;
    }
    uint64_t reader_budget=dr.total_bytes+wz.max_tensor_bytes+LIE_DIRECT_READ_ALIGN;
    uint32_t graph_rows=o.chunk>o.sessions?o.chunk:o.sessions;
    uint64_t ple_rows=(uint64_t)graph_rows*cfg->ple_heads;
    if(ple_rows>UINT32_MAX){return fail(e,LIE_RESOURCE_LIMIT,"PLE row admission exceeds U32");}
    lie_qwen4exp_ple_table_options po={LIE_QWEN4EXP_PLE_TABLE_ABI,sizeof(po),(uint32_t)ple_rows,host_budget};
    lie_qwen4exp_ple_table_sizes pz;s=lie_qwen4exp_ple_table_plan(model,&po,&pz,e);
    if(s!=LIE_OK)return s;
    /* Match the Spark native SSD reader with one persistent pool. The FIFO
     * I/O worker participates in row dispatch; the remaining workers are
     * precreated helpers. Numerical submission stays on this owner thread. */
    size_t io_argument=sizeof(lie_qwen4exp_ple_table_gather_request);
    if(o.ple_read_ahead&&lie_read_ahead_argument_bytes()>io_argument)io_argument=lie_read_ahead_argument_bytes();
    lie_io_options io_options={.slots=2,.argument_bytes=io_argument,
        .workers=o.ple_read_ahead?1u:o.io_workers,.memory_budget_bytes=SIZE_MAX};
    size_t io_bytes=0;if(lie_io_storage(&io_options,&io_bytes)!=LIE_IO_OK){return fail(e,LIE_RESOURCE_LIMIT,"Cannot size bounded PLE I/O queue");}io_options.memory_budget_bytes=io_bytes;
    lie_cuda_memory_options mo={LIE_CUDA_MEMORY_ABI,sizeof(mo),{LIE_CACHE_POOL_ABI,sizeof(lie_cache_pool_options),8192,8192,budget},UINT64_MAX};
    /* Decode graph ownership uses the shared queued allocator, including its
     * bounded event/private-pool metadata. Plan and create the same profile. */
    const uint32_t memory_events=128u;
    uint64_t mem_metadata=0;s=lie_cuda_memory_plan_queued(&mo,memory_events,&mem_metadata,e);if(s!=LIE_OK)return s;mo.metadata_budget_bytes=mem_metadata;
    int device=-1,sms=0,threads=0;cudaError_t ce=cudaGetDevice(&device);if(ce==cudaSuccess)ce=cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
    if(ce==cudaSuccess)ce=cudaDeviceGetAttribute(&threads,cudaDevAttrMaxThreadsPerMultiProcessor,device);
    if(ce!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(ce));
    lie_cuda_gdn_launch launch={0};s=lie_cuda_gdn_prepare(&launch,e);if(s!=LIE_OK)return s;
    if(launch.device!=device||launch.sms!=(uint32_t)sms){return fail(e,LIE_RESOURCE_LIMIT,"GDN launch belongs to a different CUDA device");}
    lie_cuda_row_reduce_device reduce_device={(uint32_t)sms,(uint32_t)threads};
    lie_cuda_reduce_sizes reduce_sizes={0};
    if(cfg->vocabulary>1u) {
        s=lie_cuda_reduce_plan(LIE_CUDA_REDUCE_ARGMAX_BF16,1,cfg->vocabulary,
            &reduce_device,&reduce_sizes,e);
        if(s!=LIE_OK)return s;
    }
    lie_cuda_qwen4exp_graph_storage_options go={
        .abi_version=LIE_CUDA_QWEN4EXP_GRAPH_STORAGE_ABI,.struct_bytes=sizeof(go),
        .graph={.abi_version=LIE_CUDA_QWEN4EXP_GRAPH_INIT_ABI,
            .struct_bytes=sizeof(lie_cuda_qwen4exp_graph_init_options),
            .rows=graph_rows,.head_rows=o.sessions,.kv_bits=o.kv_bits,
            .qsa_tile_rows=o.chunk<256u?o.chunk:256u,.output_f32=0,
            .gdn_launch=launch},
        .device_budget_bytes=budget,.pinned_budget_bytes=host_budget};
    lie_cuda_qwen4exp_graph_storage_sizes gz;
    s=lie_cuda_qwen4exp_graph_storage_plan(model,&go,&gz,e);
    if(s!=LIE_OK)return s;
    lie_expert_pack_layout gate_up_layout={0};
    uint64_t packed_gate_up_bytes=0;
    if(o.packed_gate_up_prefill || (o.packed_expert_decode&1u)) {
        s=lie_expert_pack_plan(wo.packed_gate_up_kind?wo.packed_gate_up_kind:LIE_EXPERT_PACK_IQ2_PAIR,cfg->expert_width,
            cfg->hidden,cfg->hidden,&gate_up_layout,e);
        if(s!=LIE_OK || !cfg->experts ||
           gate_up_layout.packed_bytes>UINT64_MAX/cfg->experts/cfg->trunk_layers) {
            return s==LIE_OK?fail(e,LIE_RESOURCE_LIMIT,"Packed gate/up budget overflows"):s;
        }
        packed_gate_up_bytes=gate_up_layout.packed_bytes*cfg->experts*cfg->trunk_layers;
    }
    lie_expert_pack_layout down_layout={0};
    uint64_t packed_down_bytes=0;
    if(o.packed_down_prefill || (o.packed_expert_decode&2u)) {
        s=lie_expert_pack_plan(LIE_EXPERT_PACK_Q2_DOWN,cfg->hidden,
            cfg->down_physical_width,cfg->down_logical_width,&down_layout,e);
        if(s!=LIE_OK || !cfg->experts ||
           down_layout.packed_bytes>UINT64_MAX/cfg->experts/cfg->trunk_layers) {
            return s==LIE_OK?fail(e,LIE_RESOURCE_LIMIT,"Packed down budget overflows"):s;
        }
        packed_down_bytes=down_layout.packed_bytes*cfg->experts*cfg->trunk_layers;
    }
    const uint64_t mandatory_weights=wz.resident_bytes-gdn_charge;
    uint64_t device_accounted=mandatory_weights,host_accounted=gguf_stats.header_bytes;
#if LIE_SPARK_IQ2_FIXED2048_PREFILL
    if (!account_bytes(&device_accounted, LIE_CUDA_IQ2_PREFILL_TABLE_BYTES))
        return fail(e, LIE_RESOURCE_LIMIT, "IQ2 prefill tables overflow the device memory estimate");
#endif
#if LIE_SPARK_Q2_FIXED2048_PREFILL
    if (!account_bytes(&device_accounted, LIE_CUDA_Q2_PREFILL_TABLE_BYTES))
        return fail(e, LIE_RESOURCE_LIMIT, "Q2 prefill tables overflow the device memory estimate");
#endif
    if(!account_bytes(&device_accounted,wz.fp8_prefill_budget_bytes)) {
        return fail(e,LIE_RESOURCE_LIMIT,"FP8 prefill sidecar admission overflows the device memory estimate");
    }
    if(!account_bytes(&device_accounted,packed_gate_up_bytes)) {
        return fail(e,LIE_RESOURCE_LIMIT,"Packed gate/up sidecars overflow the device memory estimate");
    }
    if(!account_bytes(&device_accounted,packed_down_bytes)) {
        return fail(e,LIE_RESOURCE_LIMIT,"Packed down sidecars overflow the device memory estimate");
    }
    /* Packed storage replaces the original device tensors when both phases
     * use it. Mixed raw/packed phases retain the explicitly charged sidecar. */
    if(wz.packed_resident_storage_bytes>device_accounted)return fail(e,LIE_INVALID,"Packed replacement exceeds accounted storage");
    device_accounted-=wz.packed_resident_storage_bytes;
    uint64_t runtime_rows=(uint64_t)graph_rows*cfg->ple_heads;
    uint64_t runtime_ids=runtime_rows*sizeof(uint32_t);
    lie_qwen4exp_ple_pipeline_sizes pipeline_sizes={0};
    if(o.ple_read_ahead) {
        lie_qwen4exp_ple_pipeline_options pp={(uint32_t)ple_rows,o.io_workers,host_budget};
        s=lie_qwen4exp_ple_pipeline_plan_table_sizes(&pz,&pp,&pipeline_sizes,e);
        if(s!=LIE_OK)return s;
    }
    /* Price mandatory decode loans before optional weight preparation.
     * The runtime creates exactly this same plan after the model loads. */
    lie_qwen4exp_decode_plan cohort;
    s=lie_qwen4exp_plan_decode_cohort(o.sessions,cfg->recurrent_layers,
        cfg->full_attention_layers,host_budget,&cohort,e);
    if(s!=LIE_OK)return s;
    const uint64_t host_parts[]={cohort.gdn.metadata_bytes,cohort.gdn.pinned_bytes,
        cohort.qsa_host_bytes,o.sessions>1u?runtime_ids:0u,
        o.sessions>1u&&o.ple_read_ahead?pz.scratch_bytes:0u,
        wz.metadata_bytes,wz.cscale_bytes,wz.max_tensor_bytes,
        dr.pinned_bytes,pz.metadata_bytes,o.ple_read_ahead?0u:pz.scratch_bytes,runtime_ids,
        pipeline_sizes.own_host_bytes,pipeline_sizes.worker_stack_bytes,
        o.ple_read_ahead?(uint64_t)pz.output_bytes*(LIE_QWEN4EXP_PLE_PIPELINE_SLOTS-1u):0u,
        gz.storage.pinned_bytes,gz.metadata_bytes,
        mem_metadata,(uint64_t)io_bytes,(uint64_t)io_options.workers*LIE_IO_WORKER_STACK_BYTES,
        (uint64_t)prompt_count*sizeof(int32_t),sizeof(int64_t),
        (uint64_t)o.outputs*o.sessions*sizeof(int32_t),UINT64_C(2)*MIB,
        sampler_pinned,sampler_metadata,o.client_host_bytes};
    int accounted=account_bytes(&device_accounted,cohort.device_bytes);
    for(uint32_t slot=0;slot<o.sessions;++slot) {
        accounted=accounted&&account_bytes(&device_accounted,sz.device_bytes);
        accounted=accounted&&account_bytes(&host_accounted,sz.pinned_bytes)&&
            account_bytes(&host_accounted,sz.metadata_bytes);
    }
    accounted=accounted&&
        account_bytes(&device_accounted,gz.storage.device_bytes)&&
        account_bytes(&device_accounted,sampler_device)&&
        account_bytes(&device_accounted,reduce_sizes.indices_bytes)&&
        account_bytes(&device_accounted,reduce_sizes.scratch_bytes);
    for(size_t i=0;i<sizeof(host_parts)/sizeof(host_parts[0]);++i)
        accounted=accounted&&account_bytes(&host_accounted,host_parts[i]);
    uint64_t combined_accounted=0,selected_gdn_charge=0;
    lie_qwen4exp_memory_admission admission={
        .device_bytes=device_accounted,.host_bytes=host_accounted,
        .device_budget_bytes=total_budget,.host_budget_bytes=total_host_budget,
        .integrated=observation.integrated};
    s=accounted?lie_qwen4exp_memory_admission_optional_device(&admission,
        gdn_charge,&selected_gdn_charge,&combined_accounted,e):LIE_RESOURCE_LIMIT;
    if(s!=LIE_OK)return accounted?s:fail(e,LIE_RESOURCE_LIMIT,"Complete model memory estimate overflows");
    wz.resident_bytes=mandatory_weights+selected_gdn_charge;
    device_accounted+=selected_gdn_charge;
    uint64_t selected_native_f32=0,native_f32_workspace_debit=0;
#if LIE_SPARK_NATIVE_F32_EXACT_BF16_DIAGNOSTIC
    /* Select storage only after the existing prefill arena and all mandatory
     * consumers have been admitted. Leave the established plans intact if
     * device, host or shared physical memory cannot also fit the exact view.
     * Release qualification covers the original Q2 C1 projection path. */
    int major=0,minor=0;
    if(o.sessions==1u&&cfg->down_physical_width!=cfg->expert_width&&sms==48&&
       cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device)==cudaSuccess&&
       cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,device)==cudaSuccess&&
       major==12&&minor==1) {
        uint64_t requested_device,requested_host;
        s=lie_cuda_qwen4exp_weights_native_f32_price(model,&requested_device,&requested_host,e);
        if(s!=LIE_OK)return s;
        lie_qwen4exp_memory_admission proposed=admission;
        proposed.device_bytes=device_accounted;
        proposed.host_bytes=host_accounted;
        uint64_t proposed_combined;
        if(requested_device&&account_bytes(&proposed.device_bytes,requested_device)&&
           account_bytes(&proposed.host_bytes,requested_host)&&
           lie_qwen4exp_memory_admission_check(&proposed,&proposed_combined,NULL)==LIE_OK&&
           (proposed.integrated?proposed_combined:proposed.device_bytes)<total_budget) {
            selected_native_f32=requested_device;
            native_f32_workspace_debit=proposed.integrated?
                proposed_combined-combined_accounted:requested_device;
            wz.resident_bytes+=requested_device;
            wz.metadata_bytes+=requested_host;
            device_accounted=proposed.device_bytes;
            host_accounted=proposed.host_bytes;
            combined_accounted=proposed_combined;
        }
    }
#endif
    uint32_t shared_pair_enabled=0u;
    uint64_t selected_shared_pair=0u;
#if LIE_SPARK_Q8_SHARED_PAIR_PREFILL
    shared_pair_enabled=selected_gdn_charge&&o.sessions==1u&&sms==48&&
        o.chunk==LIE_Q8_SHARED_PAIR_M&&!(o.shared_expert_fusion&1u)&&
        lie_cuda_qwen4exp_weights_shared_pair_supported(model);
    if(shared_pair_enabled) {
        /* Only prepared operands are optional. Both storage modes use the
         * same GEMM and borrow scratch already reserved by GDN and the MoE. */
        const uint64_t requested=LIE_QWEN4EXP_Q2_LAYERS*LIE_Q8_SHARED_PAIR_OPERAND_BYTES;
        lie_qwen4exp_memory_admission proposed=admission;
        proposed.device_bytes=device_accounted;
        proposed.host_bytes=host_accounted;
        uint64_t proposed_combined;
        if(account_bytes(&proposed.device_bytes,requested)&&
           lie_qwen4exp_memory_admission_check(&proposed,&proposed_combined,NULL)==LIE_OK&&
           (proposed.integrated?proposed_combined:proposed.device_bytes)<total_budget) {
            selected_shared_pair=requested;
            wz.resident_bytes+=requested;
            device_accounted=proposed.device_bytes;
            combined_accounted=proposed_combined;
        }
    }
#endif
    uint64_t runtime_device_accounted=device_accounted-sampler_device;
    uint64_t workspace_headroom=observation.integrated?
        total_budget-combined_accounted:budget-runtime_device_accounted;
    if(o.sessions>1u&&!workspace_headroom)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp decode cohort leaves no workspace");
    o.workspace_budget=workspace_headroom;
    /* runtime_create debits the shared loans once from its inclusive
     * workspace limit. The public free headroom above excludes them. */
    const uint64_t runtime_workspace=workspace_headroom+cohort.device_bytes;
    lie_cuda_qwen4exp_runtime_options ro={
        .abi_version=LIE_CUDA_QWEN4EXP_RUNTIME_ABI,.struct_bytes=sizeof(ro),
        .context_capacity=o.context,.max_rows=o.chunk,.kv_bits=o.kv_bits,
        .qsa_tile_rows=o.chunk<256u?o.chunk:256u,
        .state_device_budget_bytes=o.memory_budget,.state_pinned_budget_bytes=o.host_budget,
        .graph_device_budget_bytes=o.memory_budget,.graph_pinned_budget_bytes=o.host_budget,
        .workspace_device_budget_bytes=runtime_workspace,.host_scratch_budget_bytes=o.host_budget,
        .metadata_budget_bytes=o.host_budget,.gdn_launch=launch,
        .state_slots=o.sessions,
        .expert_decode_grouped=o.expert_decode_grouped,.shared_expert_fusion=o.shared_expert_fusion,
        .gdn_projection_fusion=o.gdn_projection_fusion,
        .qsa_projection_fusion=o.qsa_projection_fusion,
        .ple_read_ahead=o.ple_read_ahead,.ple_workers=o.io_workers,
        .packed_gate_up_prefill=o.packed_gate_up_prefill,
        .packed_down_prefill=o.packed_down_prefill,
        .packed_expert_decode=o.packed_expert_decode,
        .native_f32_workspace_debit=native_f32_workspace_debit,
        .shared_pair_workspace_debit=selected_shared_pair,.shared_pair_enabled=shared_pair_enabled};
    const lie_cuda_qwen4exp_resources_options resources={
        .abi_version=LIE_CUDA_QWEN4EXP_RESOURCES_ABI,.struct_bytes=sizeof(resources),
        .memory_events=memory_events,.reader_budget_bytes=reader_budget,
        .memory=mo,.weights=wo,.ple=po,.io=io_options};
    *out=(lie_cuda_qwen4exp_admission){.resolved=o,.resources=resources,.runtime=ro,
        .weights=wz,.state=sz,.graph=gz,.ple=pz,.pipeline=pipeline_sizes,
        .observation=observation,.device=device,.sms=sms,.io_bytes=io_bytes,
        .packed_gate_up_bytes=packed_gate_up_bytes,.packed_down_bytes=packed_down_bytes,
        .device_accounted=device_accounted,.host_accounted=host_accounted,
        .combined_accounted=combined_accounted,.total_budget=total_budget,.total_host_budget=total_host_budget,
        .gdn_prefill_charge_bytes=selected_gdn_charge,.native_f32_charge_bytes=selected_native_f32,
        .shared_pair_charge_bytes=selected_shared_pair};
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_resources_create_admitted(const lie_qwen4exp_gguf *model,
    const lie_cuda_qwen4exp_admission *plan,lie_cuda_qwen4exp_resources **out,lie_error *e) {
    if(!plan)return fail(e,LIE_INVALID,"Missing Qwen4Exp admission");
    lie_status s=lie_cuda_qwen4exp_resources_create_gdn(model,&plan->resources,
        plan->gdn_prefill_charge_bytes!=0,out,e);
#if LIE_SPARK_NATIVE_F32_EXACT_BF16_DIAGNOSTIC
    if(s==LIE_OK&&plan->native_f32_charge_bytes) {
        lie_cuda_qwen4exp_resources_view view;
        s=lie_cuda_qwen4exp_resources_borrow(*out,&view,e);
        if(s==LIE_OK)s=lie_cuda_qwen4exp_weights_native_f32_prepare(view.weights,
            plan->native_f32_charge_bytes,plan->runtime.native_f32_workspace_debit,e);
    }
#endif
#if LIE_SPARK_Q8_SHARED_PAIR_PREFILL
    if(s==LIE_OK&&plan->runtime.shared_pair_enabled) {
        lie_cuda_qwen4exp_resources_view view;
        s=lie_cuda_qwen4exp_resources_borrow(*out,&view,e);
        if(s==LIE_OK)s=lie_cuda_qwen4exp_weights_shared_pair_prepare(view.weights,
            plan->shared_pair_charge_bytes,e);
    }
#endif
    return s;
}
