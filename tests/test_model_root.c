/* SPDX-License-Identifier: MIT */
#include "lie/model_root.h"
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    unsigned calls;
    bool fail;
    bool mark_failure_in_callback;
    lie_model_root *root;
} fixture;
static lie_status close_model(void *raw,lie_error *error) {
    fixture *f=raw;++f->calls;
    /* Closing must not reenter the same owner or publish a zero count. */
    assert(lie_model_root_loans(f->root)==1);
    assert(lie_model_root_release(f->root,NULL)==LIE_INVALID);
    if(f->fail){
        if(f->mark_failure_in_callback)
            assert(lie_model_root_set_failed(f->root,true,error)==LIE_OK);
        if(error)snprintf(error->message,sizeof(error->message),"device close failed");
        return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
}
static void *wrong_owner(void *raw) {
    lie_model_root *root=raw;
    lie_error error={0};
    assert(lie_model_root_acquire(root,&error)==LIE_WRONG_OWNER);
    assert(lie_model_root_release(root,&error)==LIE_WRONG_OWNER);
    assert(lie_model_root_set_failed(root,true,&error)==LIE_WRONG_OWNER);
    return NULL;
}
int main(void) {
    lie_model_root root={0};fixture f={.root=&root,.mark_failure_in_callback=true};lie_error error={0};
    assert(lie_model_root_init(&root,close_model,&f,&error)==LIE_OK);
    assert(!lie_model_root_failed(&root));
    assert(lie_model_root_set_failed(&root,true,&error)==LIE_OK);
    assert(lie_model_root_failed(&root));
    assert(lie_model_root_set_failed(&root,false,&error)==LIE_OK);
    assert(lie_model_root_acquire(&root,&error)==LIE_OK); /* Model handle. */
    assert(lie_model_root_acquire(&root,&error)==LIE_OK); /* Sequence. */
    assert(lie_model_root_acquire(&root,&error)==LIE_OK); /* Vision prompt. */
    pthread_t thread;
    assert(!pthread_create(&thread,NULL,wrong_owner,&root));
    assert(!pthread_join(thread,NULL));
    assert(lie_model_root_release(&root,&error)==LIE_OK);
    assert(lie_model_root_loans(&root)==2&&f.calls==0);
    assert(lie_model_root_release(&root,&error)==LIE_OK);
    assert(lie_model_root_loans(&root)==1&&f.calls==0);
    f.fail=true;
    assert(lie_model_root_release(&root,&error)==LIE_BACKEND_FAILED);
    assert(!strcmp(error.message,"device close failed"));
    assert(lie_model_root_loans(&root)==1&&f.calls==1);
    assert(lie_model_root_failed(&root));
    f.fail=false;
    assert(lie_model_root_release(&root,&error)==LIE_OK);
    assert(lie_model_root_loans(&root)==0&&f.calls==2);
    assert(lie_model_root_acquire(&root,&error)==LIE_RESOURCE_LIMIT);
    assert(lie_model_root_release(&root,&error)==LIE_INVALID);
    assert(lie_model_root_set_failed(&root,false,&error)==LIE_INVALID);
    lie_model_root automatic={0};
    fixture automatic_fixture={.root=&automatic,.fail=true};
    assert(lie_model_root_init(&automatic,close_model,&automatic_fixture,&error)==LIE_OK);
    assert(lie_model_root_acquire(&automatic,&error)==LIE_OK);
    assert(lie_model_root_release(&automatic,&error)==LIE_BACKEND_FAILED);
    assert(lie_model_root_failed(&automatic));
    assert(lie_model_root_loans(&automatic)==1);
    automatic_fixture.fail=false;
    assert(lie_model_root_release(&automatic,&error)==LIE_OK);
    return 0;
}
