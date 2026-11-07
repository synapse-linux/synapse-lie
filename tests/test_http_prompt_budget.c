/* SPDX-License-Identifier: MIT */
#include "prompt_budget_wire.h"
#include <assert.h>
#include <stdio.h>
static json_object *get(json_object *j,const char *name){json_object *v=NULL;
    assert(json_object_object_get_ex(j,name,&v));return v;}
int main(void){
    lie_prompt_budget_info b={.abi_version=LIE_PROMPT_BUDGET_ABI,.struct_bytes=sizeof(b)};
    assert(!lie_http_prompt_budget_json(NULL));
    b.abi_version++;assert(!lie_http_prompt_budget_json(&b));b.abi_version--;
    b.struct_bytes--;assert(!lie_http_prompt_budget_json(&b));b.struct_bytes++;
    json_object *j=lie_http_prompt_budget_json(&b);assert(j);
    assert(!get(j,"context_tokens")&&!get(j,"prompt_tokens_required")&&!get(j,"tokenizer_status"));
    assert(!json_object_get_boolean(get(j,"observed")));json_object_put(j);
    b.observed=true;b.prompt_tokens_valid=true;b.job_id=12;b.context_tokens=262144;
    b.prompt_tokens_required=262145;b.requested_output_tokens=16384;b.output_limit=16384;
    b.tokenizer_status=LIE_BUFFER_SMALL;j=lie_http_prompt_budget_json(&b);assert(j);
    assert(json_object_get_uint64(get(j,"prompt_tokens_required"))==262145);
    assert(!json_object_get_boolean(get(j,"fits_context_budget")));
    assert(json_object_get_int(get(j,"tokenizer_status"))==LIE_BUFFER_SMALL);
    assert(json_object_object_length(j)==10);json_object_put(j);
    b.prompt_tokens_valid=false;b.tokenizer_status=LIE_INVALID;
    j=lie_http_prompt_budget_json(&b);assert(!get(j,"prompt_tokens_required"));json_object_put(j);
    b.prompt_tokens_valid=true;b.prompt_tokens_required=262140;b.automatic_output=true;
    b.requested_output_tokens=0;b.output_limit=4;b.fits_context_budget=true;b.tokenizer_status=LIE_OK;
    j=lie_http_prompt_budget_json(&b);assert(json_object_get_boolean(get(j,"automatic_output")));
    assert(json_object_get_uint64(get(j,"output_limit"))==4);json_object_put(j);
    puts("{\"CPU_fixture_only\":true,\"JSON_cases\":4,\"ABI_refusals\":3,\"raw_text_fields\":0}");
    return 0;
}
