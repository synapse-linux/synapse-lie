/* SPDX-License-Identifier: MIT */
/* Protocol projection fixture; synthetic selection, no model or GPU. */
#include "../src/kernel_plan_json.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static json_object *field(json_object *o,const char *name) {
    json_object *value=NULL;
    assert(json_object_object_get_ex(o,name,&value));
    return value;
}
int main(void) {
    lie_kernel_plan_info plan;lie_kernel_plan_info_init(&plan);
    json_object *view=lie_kernel_plan_json(&plan);
    assert(view && !json_object_get_boolean(field(view,"supported")));
    assert(!json_object_get_boolean(field(view,"launch_verified")));
    assert(!json_object_get_boolean(field(view,"host_dispatch_observed")));
    assert(json_object_array_length(field(view,"entries"))==0);
    json_object_put(view);

    plan.supported=true;plan.count=2;plan.fingerprint=UINT64_C(0xffffffffffffffff);
    snprintf(plan.provider,sizeof(plan.provider),"glm53");
    lie_kernel_plan_entry *q=&plan.entries[0];
    q->role=42;q->phase=1;q->storage_type=12;q->k=4096;q->m=8192;
    q->requested=true;q->compiled=true;q->selected_variant=2;
    snprintf(q->name,sizeof(q->name),"kda.q");
    lie_kernel_plan_entry *group=&plan.entries[1];
    group->role=UINT32_MAX;group->phase=1;group->selected_variant=7;
    snprintf(group->name,sizeof(group->name),"kda.qkv.group");
    view=lie_kernel_plan_json(&plan);assert(view);
    assert(!strcmp(json_object_get_string(field(view,"fingerprint")),
        "ffffffffffffffff"));
    json_object *rows=field(view,"entries");
    assert(json_object_array_length(rows)==2);
    json_object *first=json_object_array_get_idx(rows,0);
    assert(json_object_get_uint64(field(first,"storage_type"))==12);
    assert(!strcmp(json_object_get_string(field(first,"phase")),"decode"));
    assert(json_object_get_boolean(field(first,"requested")));
    assert(json_object_get_uint64(field(first,"dispatch_count"))==0);
    assert(!strcmp(json_object_get_string(field(first,"observed_route_mask")),
        "0000000000000000"));
    json_object *second=json_object_array_get_idx(rows,1);
    assert(json_object_get_type(field(second,"role"))==json_type_null);
    assert(json_object_get_type(field(second,"storage_type"))==json_type_null);
    json_object_put(view);
    q->dispatch_count=3;q->observed_route_mask=UINT64_C(1)<<18;
    view=lie_kernel_plan_json(&plan);assert(view);
    assert(json_object_get_boolean(field(view,"host_dispatch_observed")));
    assert(!json_object_get_boolean(field(view,"launch_verified")));
    assert(!strcmp(json_object_get_string(field(view,"scope")),
        "admitted-selection-and-host-dispatch"));
    first=json_object_array_get_idx(field(view,"entries"),0);
    assert(json_object_get_uint64(field(first,"dispatch_count"))==3);
    assert(!strcmp(json_object_get_string(field(first,"observed_route_mask")),
        "0000000000040000"));
    json_object_put(view);
    puts("Kernel plan JSON projection: PASS (synthetic, NOT-INFERENCE)");
    return 0;
}
