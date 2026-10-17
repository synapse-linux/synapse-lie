/* SPDX-License-Identifier: MIT */
#include "lie/resource_slot.h"
#include <assert.h>
#include <pthread.h>
#include <string.h>

typedef struct {lie_resource_slot *slot;unsigned closes,destroys;bool fail;} fixture;
static lie_status close_object(void *object,void *context,lie_error *error) {
    fixture *f=context;
    assert(object==f);
    ++f->closes;
    assert(!lie_resource_slot_borrow(f->slot));
    assert(lie_resource_slot_release(f->slot,NULL)==LIE_INVALID);
    if(f->fail){
        if(error)strcpy(error->message,"retained close fault");
        return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
}
static void destroy_object(void *object,void *context) {
    fixture *f=context;assert(object==f);++f->destroys;
    assert(lie_resource_slot_release(f->slot,NULL)==LIE_INVALID);
}
static void *wrong_thread(void *context) {
    fixture *f=context;
    lie_error error={0};
    assert(!lie_resource_slot_borrow(f->slot));
    assert(lie_resource_slot_adopt(f->slot,f,&error)==LIE_WRONG_OWNER);
    assert(lie_resource_slot_release(f->slot,&error)==LIE_WRONG_OWNER);
    return NULL;
}
int main(void) {
    lie_resource_slot slot={0};fixture f={.slot=&slot,.fail=true};
    lie_error error={0};
    assert(lie_resource_slot_init(&slot,close_object,destroy_object,&f,&error)==LIE_OK);
    assert(lie_resource_slot_adopt(&slot,&f,&error)==LIE_OK);
    assert(lie_resource_slot_borrow(&slot)==&f);
    assert(lie_resource_slot_adopt(&slot,&f,&error)==LIE_INVALID);
    pthread_t thread;
    assert(!pthread_create(&thread,NULL,wrong_thread,&f));
    assert(!pthread_join(thread,NULL));
    assert(lie_resource_slot_release(&slot,&error)==LIE_BACKEND_FAILED);
    assert(!strcmp(error.message,"retained close fault"));
    assert(lie_resource_slot_borrow(&slot)==&f&&f.closes==1&&!f.destroys);
    f.fail=false;
    assert(lie_resource_slot_release(&slot,&error)==LIE_OK);
    assert(!lie_resource_slot_borrow(&slot)&&f.closes==2&&f.destroys==1);
    assert(lie_resource_slot_release(&slot,&error)==LIE_OK);
    assert(f.closes==2&&f.destroys==1);
    assert(lie_resource_slot_adopt(&slot,&f,&error)==LIE_INVALID);
    lie_resource_slot empty={0};
    assert(lie_resource_slot_init(&empty,close_object,destroy_object,&f,&error)==LIE_OK);
    assert(lie_resource_slot_release(&empty,&error)==LIE_OK);
    assert(!lie_resource_slot_borrow(&empty));
    return 0;
}
