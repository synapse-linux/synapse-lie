/* SPDX-License-Identifier: MIT */
/* Explicit unsupported state/vision entry points for the owned GLM provider.
 * MTP is wired in executor.c; vision remains an explicit no-fallback refusal. */
#include "lie/executor.h"
#include "lie/preparation.h"
#include "lie/mtp.h"
#include "lie/vision.h"
#include "lie/state.h"
#include "lie/store.h"
#include "lie/steering.h"
#include "lie/activation_observer.h"
#include "lie/sampling_observer.h"
#include <stdio.h>
#define UNUSED __attribute__((unused))
static lie_status unavailable(lie_error *e) {
    if(e)snprintf(e->message,sizeof(e->message),"GLM initial provider does not implement this capability");
    return LIE_UNSUPPORTED;
}
lie_status lie_model_preparation(lie_model *m UNUSED,lie_preparation_api *out UNUSED,lie_error *e){return unavailable(e);}
int lie_backend_prefix_state_supported(void) { return 0; }
const char *lie_backend_state_format(void) { return "none"; }
lie_status lie_model_state_identity(lie_model *m UNUSED,lie_state_identity *id UNUSED,uint64_t *d UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_sequence_state_describe(lie_sequence *s UNUSED,const lie_state_layout *from UNUSED,lie_state_layout *out UNUSED,lie_error *e) { return unavailable(e); }
lie_status lie_sequence_state_read(lie_sequence *s UNUSED,const lie_state_layout *l UNUSED,void *p UNUSED,size_t n UNUSED,lie_error *e) { return unavailable(e); }
lie_status lie_sequence_state_write(lie_sequence *s UNUSED,const lie_state_layout *l UNUSED,const void *p UNUSED,size_t n UNUSED,lie_error *e) { return unavailable(e); }
lie_status lie_backend_open_vision(const char *p UNUSED,const lie_model_options *o UNUSED,uint32_t w UNUSED,const char *v UNUSED,lie_model **m UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_model_vision_info(lie_model *m UNUSED,lie_vision_info *v UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_model_prepare_vision(lie_model *m UNUSED,const lie_chat_template *t UNUSED,const lie_image_input *i UNUSED,size_t n UNUSED,int32_t *p UNUSED,size_t c UNUSED,size_t *r UNUSED,lie_vision_prompt **o UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_sequence_attach_vision(lie_sequence *s UNUSED,const lie_vision_prompt *p UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_vision_prompt_close(lie_vision_prompt **p UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_vision_prompt_cache_scope(const lie_vision_prompt *p UNUSED,unsigned char o[32] UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_backend_open_mtp_vision(const char *p UNUSED,const lie_model_options *o UNUSED,uint32_t w UNUSED,const char *d UNUSED,uint32_t n UNUSED,const char *v UNUSED,lie_model **m UNUSED,lie_error *e){return unavailable(e);}

/* Optional canonical ABI capabilities must refuse explicitly. They are not
 * inferred from a successful C1 numerical benchmark. */
lie_status lie_model_reasoning_close_tokens(lie_model *m UNUSED,int32_t *p UNUSED,
    size_t c UNUSED,size_t *n UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_sequence_resume_after_terminal(lie_sequence *s, uint32_t position, lie_error *e) {
    (void)s; (void)position; (void)e;
    return LIE_UNSUPPORTED;
}
lie_status lie_sequence_force_next_token(lie_sequence *s UNUSED,int32_t t UNUSED,
    lie_error *e){return unavailable(e);}
lie_status lie_model_activation_geometry(lie_model *m UNUSED,
    lie_activation_geometry *o UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_sequence_prefill_observed(lie_sequence *s UNUSED,const int32_t *p UNUSED,
    size_t n UNUSED,const lie_activation_observer *o UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_sequence_decode_mtp_observed(lie_sequence *s UNUSED,uint32_t n UNUSED,
    const lie_sampling_observer *v UNUSED,lie_mtp_outcome *o UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_sequences_sampling_observed(lie_sequence *const *s UNUSED,size_t n UNUSED,
    const lie_sampling_scope_observer *v UNUSED,lie_sampling_observed_operation f UNUSED,
    void *c UNUSED,lie_sampling_scope_info *o UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_backend_open_steered(const char *p UNUSED,const lie_model_options *o UNUSED,
    uint32_t w UNUSED,const char *d UNUSED,uint32_t n UNUSED,const char *v UNUSED,
    const lie_steering_model_options *s UNUSED,lie_model **m,lie_error *e){
    if(m)*m=NULL;
    return unavailable(e);
}
lie_status lie_model_steering_info(lie_model *m UNUSED,
    lie_steering_model_info *s UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_sequence_configure_steering(lie_sequence *s UNUSED,
    const lie_steering_settings *o UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_sequence_change_steering(lie_sequence *s UNUSED,
    const lie_steering_settings *o UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_sequence_steering_info(lie_sequence *s UNUSED,
    lie_steering_policy_info *o UNUSED,lie_error *e){return unavailable(e);}
lie_status lie_sequence_steering_cache_scope(lie_sequence *s UNUSED,
    const unsigned char in[32] UNUSED,unsigned char out[32] UNUSED,
    lie_error *e){return unavailable(e);}
