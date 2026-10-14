/* SPDX-License-Identifier: MIT */
#include "qwen_model_fixture.h"
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <unistd.h>
static size_t reads,fail_at;
ssize_t __real_pread(int,void*,size_t,off_t);
ssize_t __wrap_pread(int fd,void *p,size_t n,off_t at) { if(++reads==fail_at) { errno=EIO;return -1; }return __real_pread(fd,p,n,at); }
int main(void) {
    qwen_model_fixture f;qwen_model_fixture_create(&f);lie_error e={0};lie_weight_index *idx=NULL;lie_qwen_model_weights *w=NULL;
    assert(lie_weight_index_open(f.directory,&idx,&e)==LIE_OK);size_t before=reads;
    lie_status s=lie_qwen_model_weights_bind(idx,&f.config,&w,&e);if(s!=LIE_OK)fprintf(stderr,"%s\n",e.message);assert(s==LIE_OK && reads==before);
    lie_qwen_model_weight_info info;assert(lie_qwen_model_weights_info(w,&info,&e)==LIE_OK);
    assert(info.decoder_layers==2 && info.ple_count==1 && info.deferred_table_bytes==720 && info.hash_constant_bytes==56);
    assert(info.payload_bytes+info.deferred_table_bytes+info.hash_constant_bytes==f.payload_bytes);
    uint64_t total=0,source=0,staging=0;
    for(unsigned i=0;i<4;++i) { lie_qwen_model_weight_group g;assert(lie_qwen_model_weights_group(w,i,&g,&e)==LIE_OK);total+=g.packed_bytes;source+=g.payload_bytes;if(g.staging_bytes>staging)staging=g.staging_bytes;assert(g.temporary_device_bytes==((i==1 || i==2)?320u:0u)); }
    assert(total==info.packed_bytes && source==info.payload_bytes && staging==info.staging_bytes && reads==before);
    assert(lie_qwen_model_weights_group(w,4,&(lie_qwen_model_weight_group){0},&e)==LIE_INVALID);
    assert(lie_qwen_model_weights_layer(w,0)->gdn && !lie_qwen_model_weights_layer(w,0)->attention);
    assert(lie_qwen_model_weights_layer(w,1)->attention && !lie_qwen_model_weights_layer(w,1)->gdn);
    assert(!lie_qwen_model_weights_layer(w,2) && !lie_qwen_model_weights_ple(w,1));
    lie_qwen_norm_convention norm;assert(lie_qwen_model_weights_norm(w,&norm,&e)==LIE_INVALID);
    assert(lie_qwen_model_weights_verify(w,&e)==LIE_OK && lie_qwen_model_weights_norm(w,&norm,&e)==LIE_OK && norm.mode==LIE_QWEN_NORM_SCALE && norm.payload_bytes==2048);
    size_t count=reads-before;
    for(size_t i=1;i<=count;++i) { fail_at=reads+i;assert(lie_qwen_model_weights_verify(w,&e)==LIE_BACKEND_FAILED);assert(lie_qwen_model_weights_norm(w,&norm,&e)==LIE_INVALID);fail_at=0;assert(lie_qwen_model_weights_verify(w,&e)==LIE_OK); }
    lie_qwen_model_weights_close(&w);lie_qwen_model_weights_close(&w);before=reads;
    f.config.layers=3;f.config.layer_types[2]=LIE_QWEN_LINEAR;assert(lie_qwen_model_weights_bind(idx,&f.config,&w,&e)==LIE_INVALID && !w && reads==before);f.config.layers=2;
    f.config.ple_layers[0]=1;assert(lie_qwen_model_weights_bind(idx,&f.config,&w,&e)==LIE_INVALID && !w && reads==before);f.config.ple_layers[0]=0;
    f.config.ple_count=2;assert(lie_qwen_model_weights_bind(idx,&f.config,&w,&e)==LIE_INVALID && !w && reads==before);f.config.ple_count=1;
    f.config.ngram_seed++;assert(lie_qwen_model_weights_bind(idx,&f.config,&w,&e)==LIE_OK);assert(lie_qwen_model_weights_verify(w,&e)==LIE_INVALID);assert(lie_qwen_model_weights_norm(w,&norm,&e)==LIE_INVALID);lie_qwen_model_weights_close(&w);
    lie_weight_index_close(&idx);qwen_model_fixture_close(&f);puts("Complete model catalogue, bounded verification, accounting and partial cleanup: PASS (CPU ONLY)");return 0;
}
