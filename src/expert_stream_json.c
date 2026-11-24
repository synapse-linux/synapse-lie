/* SPDX-License-Identifier: MIT */
#include "expert_stream_json.h"
#include <string.h>
static void number(json_object *o,const char *name,uint64_t value,bool available) {
    json_object_object_add(o,name,available?json_object_new_uint64(value):NULL);
}
json_object *lie_expert_stream_json(const lie_core_expert_stream_info *i) {
    if(!i || i->abi_version!=LIE_CORE_EXPERT_STREAM_INFO_ABI || i->struct_bytes!=sizeof(*i) ||
       !memchr(i->owner,0,sizeof(i->owner)) || !memchr(i->priority,0,sizeof(i->priority)))return NULL;
    json_object *o=json_object_new_object(),*phases=json_object_new_object(),*ram=json_object_new_object();
    if(!o || !phases || !ram) {json_object_put(o);json_object_put(phases);json_object_put(ram);return NULL;}
    json_object_object_add(o,"schema",json_object_new_int(1));
    json_object_object_add(o,"requested",json_object_new_boolean(i->requested));
    json_object_object_add(o,"available",json_object_new_boolean(i->available));
    json_object_object_add(o,"owner",json_object_new_string(i->owner));
    json_object_object_add(o,"priority",json_object_new_string(i->priority));
    number(o,"priority_version",i->priority_version,true);
    number(o,"bundle_part_limit",i->bundle_part_limit,true);
    json_object_object_add(o,"scope",json_object_new_string("admission-and-completed-call-summaries-not-live-device-counters"));
    number(o,"cache_slots",i->cache_slots,i->available);number(o,"pinned_slots",i->pinned_slots,i->available);
    number(o,"cache_bytes",i->cache_bytes,i->available);number(o,"occupied_bytes",i->occupied_bytes,i->available);
    number(o,"read_bytes",i->read_bytes,i->available);
    number(o,"transfer_bytes",i->transfer_bytes,i->available);number(o,"completed_loads",i->completed_loads,i->available);
    number(o,"evictions",i->evictions,i->available);
    for(unsigned p=0;p<2;++p) {
        json_object *row=json_object_new_object();
        if(!row) {json_object_put(o);json_object_put(phases);json_object_put(ram);return NULL;}
        number(row,"started",i->calls_started[p],i->available);number(row,"finished",i->calls_finished[p],i->available);
        number(row,"regions",i->regions[p],i->available);number(row,"windows",i->windows[p],i->available);
        json_object_object_add(phases,p?"decode":"prefill",row);
    }
    json_object_object_add(ram,"activation",json_object_new_string("OPTIONAL"));
    json_object_object_add(ram,"implementation",json_object_new_string("NOT_IMPLEMENTED"));
    json_object_object_add(ram,"available",json_object_new_boolean(false));
    json_object_object_add(o,"additional_ram",ram);json_object_object_add(o,"phases",phases);
    return o;
}
