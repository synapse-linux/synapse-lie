/* SPDX-License-Identifier: MIT */
#include "lie/model_root.h"
#include <stdio.h>
#include <stdint.h>

static lie_status refuse(lie_error *error, lie_status code, const char *text) {
    if(error)snprintf(error->message,sizeof(error->message),"%s",text);
    return code;
}
static lie_status check(lie_model_root *root,lie_error *error) {
    if(!root||!root->initialized)return refuse(error,LIE_INVALID,"Missing model root");
    if(!lie_model_root_on_owner_thread(root))
        return refuse(error,LIE_WRONG_OWNER,"Model root belongs to another owner");
    if(root->closing)return refuse(error,LIE_INVALID,"Model root close reentry");
    return LIE_OK;
}
lie_status lie_model_root_init(lie_model_root *root,lie_model_root_close close,
                               void *context,lie_error *error) {
    if(!root||root->initialized||!close)
        return refuse(error,LIE_INVALID,"Invalid model root binding");
    *root=(lie_model_root){.owner=pthread_self(),.close=close,.context=context,
                           .initialized=true};
    return LIE_OK;
}
lie_status lie_model_root_acquire(lie_model_root *root,lie_error *error) {
    lie_status status=check(root,error);if(status!=LIE_OK)return status;
    if(root->loading)
        return refuse(error,LIE_INVALID,"Model load is not complete");
    if(root->complete||root->loans==SIZE_MAX)
        return refuse(error,LIE_RESOURCE_LIMIT,"Model root cannot accept a loan");
    ++root->loans;return LIE_OK;
}
lie_status lie_model_root_release(lie_model_root *root,lie_error *error) {
    lie_status status=check(root,error);if(status!=LIE_OK)return status;
    if(root->loading)
        return refuse(error,LIE_INVALID,"Model load must be aborted before close");
    if(!root->loans)return refuse(error,LIE_INVALID,"Model root has no loan");
    if(root->loans>1){--root->loans;return LIE_OK;}
    root->closing=true;
    status=root->close(root->context,error);
    root->closing=false;
    if(status!=LIE_OK){root->failed=true;return status;}
    root->loans=0;root->complete=true;
    return LIE_OK;
}
size_t lie_model_root_loans(const lie_model_root *root) {
    return root&&root->initialized?root->loans:0;
}
bool lie_model_root_on_owner_thread(const lie_model_root *root) {
    return root&&root->initialized&&pthread_equal(root->owner,pthread_self());
}
lie_status lie_model_root_begin_load(lie_model_root *root,lie_error *error) {
    lie_status status=check(root,error);if(status!=LIE_OK)return status;
    if(root->complete||root->loading||root->loans||root->failed)
        return refuse(error,LIE_INVALID,"Model root cannot begin load");
    root->loans=1;
    root->failed=true;
    root->loading=true;
    return LIE_OK;
}
lie_status lie_model_root_complete_load(lie_model_root *root,lie_error *error) {
    lie_status status=check(root,error);if(status!=LIE_OK)return status;
    if(!root->loading||root->loans!=1||!root->failed)
        return refuse(error,LIE_INVALID,"Model root has no active load");
    root->loading=false;
    root->failed=false;
    return LIE_OK;
}
lie_status lie_model_root_abort_load(lie_model_root *root,lie_error *error) {
    lie_status status=check(root,error);if(status!=LIE_OK)return status;
    if(!root->loading||root->loans!=1||!root->failed)
        return refuse(error,LIE_INVALID,"Model root has no active load");
    root->loading=false;
    return LIE_OK;
}
lie_status lie_model_root_set_failed(lie_model_root *root, bool failed,
    lie_error *error) {
    if (!root || !root->initialized)
        return refuse(error, LIE_INVALID, "Missing model root");
    if (!lie_model_root_on_owner_thread(root))
        return refuse(error, LIE_WRONG_OWNER, "Model root belongs to another owner");
    if (root->complete)
        return refuse(error, LIE_INVALID, "Model root already closed");
    if(root->loading&&!failed)
        return refuse(error,LIE_INVALID,"Model load is not complete");
    root->failed = failed;
    return LIE_OK;
}
bool lie_model_root_failed(const lie_model_root *root) {
    return root && root->initialized && root->failed;
}
