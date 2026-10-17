/* SPDX-License-Identifier: MIT */
#include "lie/resource_slot.h"
#include <stdio.h>

static lie_status refuse(lie_error *error, lie_status status, const char *message) {
    if (error) snprintf(error->message, sizeof(error->message), "%s", message);
    return status;
}
static lie_status check(lie_resource_slot *slot, lie_error *error) {
    if (!slot || !slot->initialized)
        return refuse(error, LIE_INVALID, "Missing resource slot");
    if (!pthread_equal(slot->owner, pthread_self()))
        return refuse(error, LIE_WRONG_OWNER, "Resource slot belongs to another owner");
    if (slot->closing)
        return refuse(error, LIE_INVALID, "Resource slot close reentry");
    return LIE_OK;
}
lie_status lie_resource_slot_init(lie_resource_slot *slot,
    lie_resource_slot_close_fn close, lie_resource_slot_destroy_fn destroy,
    void *context, lie_error *error) {
    if (!slot || slot->initialized || !close || !destroy)
        return refuse(error, LIE_INVALID, "Invalid resource slot binding");
    *slot = (lie_resource_slot){.owner=pthread_self(), .context=context,
        .close=close, .destroy=destroy, .initialized=true};
    return LIE_OK;
}
lie_status lie_resource_slot_adopt(lie_resource_slot *slot, void *object,
    lie_error *error) {
    lie_status status=check(slot,error);if(status!=LIE_OK)return status;
    if (!object || slot->object || slot->complete)
        return refuse(error, LIE_INVALID, "Resource slot cannot adopt object");
    slot->object=object;
    return LIE_OK;
}
void *lie_resource_slot_borrow(const lie_resource_slot *slot) {
    if (!slot || !slot->initialized || slot->closing || slot->complete ||
        !pthread_equal(slot->owner,pthread_self())) return NULL;
    return slot->object;
}
lie_status lie_resource_slot_release(lie_resource_slot *slot, lie_error *error) {
    lie_status status=check(slot,error);if(status!=LIE_OK)return status;
    if (slot->complete)return LIE_OK;
    if (!slot->object){slot->complete=true;return LIE_OK;}
    slot->closing=true;
    status=slot->close(slot->object,slot->context,error);
    if(status!=LIE_OK){slot->closing=false;return status;}
    slot->destroy(slot->object,slot->context);
    slot->object=NULL;
    slot->complete=true;
    slot->closing=false;
    return LIE_OK;
}
