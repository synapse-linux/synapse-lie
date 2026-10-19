/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "lie/model_files.h"
#include "lie/model_open.h"
#include "lie/model_root.h"
#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    lie_model_root root;
    lie_model_files *files;
    lie_error error;
    lie_model_open_stage fail;
    unsigned calls, closes;
    int descriptor;
    bool published;
} fixture;

static lie_status close_model(void *context,lie_error *error) {
    fixture *f=context;
    ++f->closes;
    return lie_model_files_close(&f->files,error);
}

static lie_status run_stage(void *context,lie_model_open_stage stage) {
    fixture *f=context;
    assert((unsigned)stage==f->calls++);
    lie_status status=LIE_OK;
    switch(stage) {
      case LIE_MODEL_OPEN_FILE_WITNESS:
        status=lie_model_files_witness(f->files,f->descriptor,&f->error);
        break;
      case LIE_MODEL_OPEN_PUBLISH:
        status=lie_model_root_begin_load(&f->root,&f->error);
        if(status==LIE_OK)f->published=true;
        break;
      case LIE_MODEL_OPEN_BIND:
        status=lie_model_files_pin(f->files,f->descriptor,&f->error);
        break;
      case LIE_MODEL_OPEN_SEAL:
        status=lie_model_files_seal(f->files,&f->error);
        break;
      default:break;
    }
    if(status!=LIE_OK)return status;
    if(stage==f->fail) {
        snprintf(f->error.message,sizeof(f->error.message),"injected model stage failure");
        return LIE_BACKEND_FAILED;
    }
    if(stage==LIE_MODEL_OPEN_SEAL)
        return lie_model_root_complete_load(&f->root,&f->error);
    return LIE_OK;
}

static void scenario(lie_model_open_stage fail) {
    fixture f={.fail=fail};
    char path[]="/tmp/lie-model-open-lifetime-XXXXXX";
    f.descriptor=mkstemp(path);
    assert(f.descriptor>=0);
    assert(write(f.descriptor,"model",5)==5);
    assert(lie_model_files_open(&f.files,&f.error)==LIE_OK);
    assert(lie_model_root_init(&f.root,close_model,&f,&f.error)==LIE_OK);
    lie_model_open_stage failed=LIE_MODEL_OPEN_STAGE_COUNT;
    lie_status status=lie_model_open_run(run_stage,&f,&failed);
    if(fail==LIE_MODEL_OPEN_STAGE_COUNT) {
        assert(status==LIE_OK&&failed==LIE_MODEL_OPEN_STAGE_COUNT);
        assert(f.published&&!lie_model_root_failed(&f.root));
        assert(lie_model_files_validate(f.files,&f.error)==LIE_OK);
    } else {
        assert(status==LIE_BACKEND_FAILED&&failed==fail);
        assert(!strcmp(f.error.message,"injected model stage failure"));
        assert(f.calls==(unsigned)fail+1);
        if(f.published) {
            assert(lie_model_root_abort_load(&f.root,&f.error)==LIE_OK);
            assert(lie_model_root_failed(&f.root));
        } else {
            assert(lie_model_root_loans(&f.root)==0);
        }
    }
    if(f.published) {
        assert(lie_model_root_loans(&f.root)==1);
        assert(lie_model_root_release(&f.root,&f.error)==LIE_OK);
        assert(f.closes==1&&!f.files);
    } else {
        assert(lie_model_files_close(&f.files,&f.error)==LIE_OK);
        assert(f.closes==0);
    }
    assert(close(f.descriptor)==0);
    assert(unlink(path)==0);
}

int main(void) {
    for(int stage=0;stage<LIE_MODEL_OPEN_STAGE_COUNT;++stage)
        scenario((lie_model_open_stage)stage);
    scenario(LIE_MODEL_OPEN_STAGE_COUNT);
    return 0;
}
