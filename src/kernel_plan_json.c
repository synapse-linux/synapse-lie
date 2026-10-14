/* SPDX-License-Identifier: MIT */
#include "kernel_plan_json.h"
#include <stdio.h>

static void integer(json_object *o,const char *key,uint64_t value) {
    json_object_object_add(o,key,json_object_new_uint64(value));
}
static void boolean(json_object *o,const char *key,bool value) {
    json_object_object_add(o,key,json_object_new_boolean(value));
}
json_object *lie_kernel_plan_json(const lie_kernel_plan_info *plan) {
    if(!plan || plan->abi_version!=LIE_KERNEL_PLAN_ABI ||
       plan->struct_bytes!=sizeof(*plan) ||
       plan->count>LIE_KERNEL_PLAN_MAX_ENTRIES)return NULL;
    json_object *o=json_object_new_object();
    if(!o)return NULL;
    integer(o,"abi",plan->abi_version);
    boolean(o,"supported",plan->supported);
    boolean(o,"launch_verified",false);
    bool observed=false;
    for(uint32_t i=0;i<plan->count;++i)
        if(plan->entries[i].dispatch_count)observed=true;
    boolean(o,"host_dispatch_observed",observed);
    json_object_object_add(o,"scope",json_object_new_string(
        observed?"admitted-selection-and-host-dispatch":
                 "admitted-static-selection"));
    json_object_object_add(o,"provider",plan->supported?
        json_object_new_string(plan->provider):NULL);
    char fingerprint[17];
    snprintf(fingerprint,sizeof(fingerprint),"%016llx",
        (unsigned long long)plan->fingerprint);
    json_object_object_add(o,"fingerprint",plan->supported?
        json_object_new_string(fingerprint):NULL);
    json_object *entries=json_object_new_array();
    if(!entries){json_object_put(o);return NULL;}
    for(uint32_t i=0;i<plan->count;++i){
        const lie_kernel_plan_entry *entry=&plan->entries[i];
        json_object *row=json_object_new_object();
        if(!row){json_object_put(entries);json_object_put(o);return NULL;}
        json_object_object_add(row,"name",json_object_new_string(entry->name));
        json_object_object_add(row,"role",entry->role==UINT32_MAX?NULL:
            json_object_new_uint64(entry->role));
        json_object_object_add(row,"phase",json_object_new_string(
            entry->phase==0?"prefill":"decode"));
        json_object_object_add(row,"storage_type",entry->role==UINT32_MAX?NULL:
            json_object_new_uint64(entry->storage_type));
        integer(row,"k",entry->k);integer(row,"m",entry->m);
        integer(row,"experts",entry->experts);
        boolean(row,"requested",entry->requested);
        boolean(row,"compiled",entry->compiled);
        integer(row,"selected_variant",entry->selected_variant);
        integer(row,"fallback_reason",entry->fallback_reason);
        integer(row,"dispatch_count",entry->dispatch_count);
        char observed[17];
        snprintf(observed,sizeof(observed),"%016llx",
            (unsigned long long)entry->observed_route_mask);
        json_object_object_add(row,"observed_route_mask",
            json_object_new_string(observed));
        json_object_array_add(entries,row);
    }
    json_object_object_add(o,"entries",entries);
    return o;
}
