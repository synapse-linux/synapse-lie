/* SPDX-License-Identifier: MIT */
/* Optional capabilities not yet bound by the owned CUDA Qwen executor. */
#include "lie/executor.h"
#include "lie/preparation.h"
lie_status lie_model_preparation(lie_model *m, lie_preparation_api *out, lie_error *e) {
    (void)m; (void)out; (void)e;
    /* Synchronous provider until the prepared-row binding is qualified. */
    return LIE_UNSUPPORTED;
}
#include "lie/mtp.h"
#include "lie/sampling_observer.h"
#include "lie/activation_observer.h"
#include "lie/vision.h"
#include "lie/state.h"
#include "lie/store.h"
#include "lie/steering.h"
#include <stdio.h>
#define UNUSED __attribute__((unused))
static lie_status unavailable(lie_error *e) {
    if (e) snprintf(e->message,sizeof(e->message),"This capability is not bound by the CUDA Qwen executor");
    return LIE_UNSUPPORTED;
}




lie_status lie_model_activation_geometry(lie_model *m UNUSED,lie_activation_geometry *out UNUSED,lie_error *e) {
    return unavailable(e);
}
lie_status lie_sequence_prefill_observed(lie_sequence *s UNUSED,const int32_t *tokens UNUSED,size_t n UNUSED,
    const lie_activation_observer *observer UNUSED,lie_error *e) { return unavailable(e); }





int lie_backend_is_synthetic(void) { return 0; }
lie_status lie_gufo_open(const char *p UNUSED, const lie_model_options *o UNUSED, lie_model **m UNUSED, lie_error *e) { return unavailable(e); }













lie_status lie_sequence_sampling_logits(lie_sequence *s UNUSED, float *p UNUSED,
                                        size_t c UNUSED, size_t *n UNUSED,
                                        lie_error *e) {
  return unavailable(e);
}




/* Admission requires a valid neutral view even without a typed CUDA catalog. */
lie_status lie_model_kernel_plan_snapshot(lie_model *m UNUSED,
    lie_kernel_plan_info *out, lie_error *e) {
  if (!out || out->abi_version != LIE_KERNEL_PLAN_ABI ||
      out->struct_bytes != sizeof(*out)) {
    if (e) snprintf(e->message, sizeof(e->message), "invalid kernel plan snapshot");
    return LIE_INVALID;
  }
  lie_kernel_plan_info_init(out);
  return LIE_OK;
}

lie_status lie_model_attention_dispatch_snapshot(lie_model *m UNUSED,
    lie_attention_dispatch_info *out,lie_error *e) {
  if(!out||out->abi_version!=LIE_ATTENTION_DISPATCH_ABI||out->struct_bytes!=sizeof(*out)) {
    if(e)snprintf(e->message,sizeof(e->message),"invalid attention dispatch snapshot");
    return LIE_INVALID;
  }
  lie_attention_dispatch_info_init(out);
  return LIE_OK;
}


lie_status lie_backend_open_mtp(const char *p UNUSED,const lie_model_options *o UNUSED,uint32_t w UNUSED,const char *d UNUSED,uint32_t n UNUSED,lie_model **m UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_sequences_decode_mtp(lie_sequence *const *s UNUSED,const uint32_t *l UNUSED,size_t n UNUSED,lie_mtp_outcome *o UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_sequence_decode_mtp_observed(lie_sequence *s UNUSED,uint32_t n UNUSED,
    const lie_sampling_observer *v UNUSED,lie_mtp_outcome *o UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_sequences_sampling_observed(lie_sequence *const *s UNUSED,size_t n UNUSED,
    const lie_sampling_scope_observer *v UNUSED,lie_sampling_observed_operation f UNUSED,
    void *c UNUSED,lie_sampling_scope_info *o UNUSED,lie_error *e){return unavailable(e);}

lie_status lie_model_mtp_info(lie_model *m UNUSED,lie_mtp_info *i UNUSED,lie_error *e){return unavailable(e);}

lie_status lie_backend_open_vision(const char *p UNUSED,const lie_model_options *o UNUSED,uint32_t w UNUSED,const char *v UNUSED,lie_model **m UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_model_vision_info(lie_model *m UNUSED,lie_vision_info *v UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_model_prepare_vision(lie_model *m UNUSED,const lie_chat_template *t UNUSED,const lie_image_input *i UNUSED,size_t n UNUSED,int32_t *p UNUSED,size_t c UNUSED,size_t *r UNUSED,lie_vision_prompt **o UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_sequence_attach_vision(lie_sequence *s UNUSED,const lie_vision_prompt *p UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_vision_prompt_close(lie_vision_prompt **p UNUSED,lie_error *e){return unavailable(e);}

lie_status lie_vision_prompt_cache_scope(const lie_vision_prompt *p UNUSED,unsigned char o[32] UNUSED,lie_error *e){return unavailable(e);}

lie_status lie_backend_open_mtp_vision(const char *p UNUSED,const lie_model_options *o UNUSED,uint32_t w UNUSED,const char *d UNUSED,uint32_t n UNUSED,const char *v UNUSED,lie_model **m UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_backend_open_steered(const char *p UNUSED,const lie_model_options *o UNUSED,uint32_t w UNUSED,
  const char *d UNUSED,uint32_t n UNUSED,const char *v UNUSED,const lie_steering_model_options *s UNUSED,
  lie_model **m UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_model_steering_info(lie_model *m UNUSED,lie_steering_model_info *s UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_sequence_configure_steering(lie_sequence *s UNUSED,const lie_steering_settings *o UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_sequence_change_steering(lie_sequence *s UNUSED,const lie_steering_settings *o UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_sequence_steering_info(lie_sequence *s UNUSED,lie_steering_policy_info *o UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_sequence_steering_cache_scope(lie_sequence *s UNUSED,const unsigned char in[32] UNUSED,unsigned char out[32] UNUSED,lie_error *e){return unavailable(e);}
