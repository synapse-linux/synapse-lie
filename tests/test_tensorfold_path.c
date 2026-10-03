/* SPDX-License-Identifier: MIT */
#include "lie/tensorfold_path.h"
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
static lie_tensorfold_path *engine;static lie_error error;
static void *foreign(void *unused) {
    (void)unused;const char *s=NULL;size_t n=0;
    assert(lie_tensorfold_path_header(engine,&s,&n,&error)==LIE_WRONG_OWNER && !s);
    assert(lie_tensorfold_path_enable_reactive(engine,"/fixture.so",8,0,&error)==LIE_WRONG_OWNER);
    lie_tensorfold_path *copy=engine;assert(lie_tensorfold_path_close(&copy,&error)==LIE_WRONG_OWNER && copy==engine);return NULL;
}
int main(void) {
    lie_tensorfold_path_options o={.root=LIE_TF_FIXTURE_ROOT,.model="/fixture",.context=64,.slots=2,.depth=0,
                                   .confidence=.6,.kv="int8",.version="v0.6.1",.vision=1};
    lie_tensorfold_path_options bad=o;bad.slots=0;assert(lie_tensorfold_path_open(&bad,&engine,&error)==LIE_INVALID && !engine);
    bad=o;bad.version="v0.6.0";assert(lie_tensorfold_path_open(&bad,&engine,&error)==LIE_INVALID && !engine);
    bad=o;bad.source_root="relative";assert(lie_tensorfold_path_open(&bad,&engine,&error)==LIE_INVALID && !engine);
    bad=o;bad.vision=2;assert(lie_tensorfold_path_open(&bad,&engine,&error)==LIE_INVALID && !engine);
    assert(lie_tensorfold_path_open(&o,&engine,&error)==LIE_OK);
    assert(lie_tensorfold_path_enable_reactive(engine,"relative",8,0,&error)==LIE_INVALID);
    assert(lie_tensorfold_path_enable_reactive(engine,"/fixture.so",0,0,&error)==LIE_INVALID);
    assert(lie_tensorfold_path_enable_reactive(engine,"/fixture.so",65,0,&error)==LIE_INVALID);
    const char *s=NULL;size_t n=0;assert(lie_tensorfold_path_header(engine,&s,&n,&error)==LIE_OK && n==strlen(s) && strstr(s,"CPU_ONLY_NO_MODEL"));
    assert(strstr(s,"v0.6.1") && strstr(s,"\"vision\": true"));
    assert(lie_tensorfold_path_header(engine,NULL,&n,&error)==LIE_INVALID);
    pthread_t t;assert(!pthread_create(&t,NULL,foreign,NULL));assert(!pthread_join(t,NULL));
    lie_sampling sample={UINT64_MAX,1,.95,20};int32_t ids[]={1,2};
    assert(lie_tensorfold_path_run(engine,ids,2,4,2,&sample,0,&s,&n,&error)==LIE_OK && strstr(s,"18446744073709551615"));
    int32_t invalid=-1;const char *unchanged=s;size_t bytes=n;
    assert(lie_tensorfold_path_run(engine,&invalid,1,4,2,&sample,0,&s,&n,&error)==LIE_INVALID && s==unchanged && n==bytes);
    invalid=3;assert(lie_tensorfold_path_run(engine,&invalid,1,4,2,&sample,0,&s,&n,&error)==LIE_BACKEND_FAILED && strstr(error.message,"Fixture completion failed") && s==unchanged && n==bytes);
    assert(lie_tensorfold_path_run(engine,ids,2,4,2,&sample,0,&s,&n,&error)==LIE_BACKEND_FAILED);
    assert(lie_tensorfold_path_close(&engine,&error)==LIE_OK && !engine);
    assert(lie_tensorfold_path_open(&o,&engine,&error)==LIE_UNSUPPORTED && !engine);
    puts("Complete-path C17 ownership, loans, exact argument transfer and failure latch PASS (CPU FIXTURE ONLY)");return 0;
}
