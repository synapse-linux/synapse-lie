/* SPDX-License-Identifier: MIT */
/* Real C17 inference/throughput functions with synthetic provider returns.
 * NOT-INFERENCE: no model, numerical forward, device or HTTP client. */
#include "lie/inference.h"
#include "throughput.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static lie_status row_status, call_status;
static int invalid_frontier;
static unsigned long opaque_storage;

lie_status lie_sequence_decode(lie_sequence *s, lie_decode_result *out, lie_error *e) {
  (void)s; (void)e;
  *out = (lie_decode_result){.token=2,.emitted=1,.position=invalid_frontier?128:5};
  return row_status;
}
lie_status lie_sequences_decode(lie_sequence *const *s, size_t n,
                                lie_decode_outcome *out, lie_error *e) {
  for (size_t i=0;i<n;++i) {
    out[i].status=lie_sequence_decode(s[i],&out[i].result,e);
  }
  return call_status;
}
lie_status lie_sequences_decode_mtp(lie_sequence *const *s, const uint32_t *limits,
                                    size_t n, lie_mtp_outcome *out, lie_error *e) {
  (void)s;(void)limits;(void)e;
  for (size_t i=0;i<n;++i)
    out[i]=(lie_mtp_outcome){.status=row_status,.tokens={2},.emitted=1,
                            .position=invalid_frontier?128:5};
  return call_status;
}

static void check(const char *name, unsigned steps, lie_status provided,
                  lie_status aggregate, int bad, lie_status expected,
                  lie_status expected_row) {
  row_status=provided;call_status=aggregate;invalid_frontier=bad;
  lie_inference_row row={.sequence=(lie_sequence *)&opaque_storage,.position=4,
      .context=128,.vocab=32,.step_tokens=steps,.selected=true,
      .reservation={.tokens=steps}};
  lie_inference_batch batch={.rows=&row,.count=1,.selected=1};
  lie_error error={0};
  lie_status rc=lie_inference_run(&batch,&error);
  assert(rc==expected && row.outcome.status==expected_row);
  if(rc==LIE_BACKEND_FAILED)
    assert(!row.outcome.result.emitted && !row.burst.emitted);
  lie_phase_throughput measured={.valid=true};
  bool failed=rc!=LIE_OK||row.outcome.status!=LIE_OK;
  uint64_t tokens=failed?0:row.outcome.result.emitted;
  lie_throughput_record(&measured,tokens,10,true,failed);
  assert(measured.calls==1 && measured.failed_calls==(failed?1u:0u));
  assert(measured.valid==!failed);
  printf("{\"case\":\"%s\",\"aggregate_ok\":%s,\"row_cancelled\":%s,"
         "\"aggregate_backend_failed\":%s,\"failed_calls\":%llu,"
         "\"NOT_INFERENCE\":true}\n",name,rc==LIE_OK?"true":"false",
         row.outcome.status==LIE_CANCELLED?"true":"false",
         rc==LIE_BACKEND_FAILED?"true":"false",(unsigned long long)measured.failed_calls);
}

int main(void) {
  check("AR_success",1,LIE_OK,LIE_OK,0,LIE_OK,LIE_OK);
  check("AR_cancelled",1,LIE_CANCELLED,LIE_OK,0,LIE_OK,LIE_CANCELLED);
  check("AR_backend_fault",1,LIE_BACKEND_FAILED,LIE_OK,0,LIE_BACKEND_FAILED,LIE_BACKEND_FAILED);
  check("MTP_success",4,LIE_OK,LIE_OK,0,LIE_OK,LIE_OK);
  check("MTP_cancelled",4,LIE_CANCELLED,LIE_OK,0,LIE_OK,LIE_CANCELLED);
  check("MTP_backend_fault_with_cancelled_row",4,LIE_CANCELLED,LIE_BACKEND_FAILED,0,
        LIE_BACKEND_FAILED,LIE_BACKEND_FAILED);
  check("invalid_completed_frontier",4,LIE_OK,LIE_OK,1,LIE_BACKEND_FAILED,LIE_BACKEND_FAILED);
  return 0;
}
