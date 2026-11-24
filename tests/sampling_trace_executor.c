/* SPDX-License-Identifier: MIT */
/* Synthetic core/HTTP observation only. These are not neural sampler rows. */
#define lie_sequences_sampling_observed fixture_unavailable_sampling_scope
#include "fake_executor.c"
#undef lie_sequences_sampling_observed
lie_status lie_sequences_sampling_observed(lie_sequence *const *rows,size_t n,
    const lie_sampling_scope_observer *observer,lie_sampling_observed_operation operation,
    void *context,lie_sampling_scope_info *info,lie_error *e) {
  if(getenv("LIE_TEST_SAMPLING_SCOPE_UNSUPPORTED"))return LIE_UNSUPPORTED;
  float logits[]={0,1};
  lie_sampling_observation decision={.abi_version=LIE_SAMPLING_OBSERVER_ABI,
    .struct_bytes=sizeof(decision),.kind=LIE_SAMPLING_OBSERVE_TARGET_DRAW,
    .token=1,.rng_before=17,.rng_after=19,.logits=logits,.logit_count=2};
  lie_sampling_scope_controls controls={.abi_version=LIE_SAMPLING_SCOPE_ABI,
    .struct_bytes=sizeof(controls)};
  lie_sampling_policy_init(&controls.policy);
  for(size_t i=0;i<n;++i) {
    assert(rows[i]);owner(rows[i]->model);
    observer->observe(observer->context,i,&decision,&controls);
  }
  lie_status rc=operation(context,e);
  *info=(lie_sampling_scope_info){LIE_SAMPLING_SCOPE_ABI,sizeof(*info),n,0,0,(uint32_t)n};
  return rc;
}
