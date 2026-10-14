/* SPDX-License-Identifier: MIT */
#include "lie/glm53.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Check failed at line %d: %s\n",__LINE__,#x); exit(90); } } while (0)
int main(int argc, char **argv) {
    CHECK(argc==3);
    FILE *f=fopen(argv[1],"rb"); CHECK(f);
    CHECK(!fseek(f,0,SEEK_END)); long size=ftell(f); CHECK(size>0 && size<LIE_GGUF_HEADER_LIMIT);
    CHECK(!fseek(f,0,SEEK_SET)); unsigned char *data=malloc((size_t)size); CHECK(data);
    CHECK(fread(data,1,(size_t)size,f)==(size_t)size); CHECK(!fclose(f));
    lie_gguf_catalog *c=NULL;
    lie_glm53_model *m=NULL;
    lie_error e={{0}};
    lie_status status=lie_gguf_catalog_parse(data,(size_t)size,strtoull(argv[2],NULL,10),&c,&e);
    free(data);
    if(status==LIE_OK) {
        lie_gguf_catalog *before=c;
        status=lie_glm53_model_admit(&c,&m,&e);
        CHECK(status==LIE_OK ? c==NULL : c==before);
    }
    if(status!=LIE_OK) {
        CHECK(!m); fprintf(stderr,"%s\n",e.message); lie_gguf_catalog_close(&c); return (int)status;
    }
    const lie_glm53_info *i=lie_glm53_model_info(m);
    CHECK(i->kda_layers==34 && i->dsa_layers==11 && i->trunk_layers==45 && i->mtp_layers==1);
    /* Schema availability is independent of an admitted GPU executor. */
    CHECK(i->ar_ready && i->mtp_ready && !i->vision_ready);
    CHECK(lie_glm53_require_execution(m,&e)==LIE_UNSUPPORTED);
    CHECK(i->padding==154821 && i->bos==154822);
    CHECK(lie_glm53_is_stop(m,154820) && lie_glm53_is_stop(m,154827) && lie_glm53_is_stop(m,154829));
    CHECK(!lie_glm53_is_stop(m,154821) && !lie_glm53_is_stop(m,0));
    CHECK(lie_glm53_weight(m,0,LIE_GLM53_KDA_Q)->type==12);
    CHECK(lie_glm53_weight(m,3,LIE_GLM53_FFN_GATE_EXPS)->type==16);
    CHECK(lie_glm53_weight(m,3,LIE_GLM53_FFN_DOWN_EXPS)->type==10);
    CHECK(!lie_glm53_weight(m,45,LIE_GLM53_HC_ATTN_FN));
    CHECK(lie_glm53_weight(m,45,LIE_GLM53_NEXTN_EH_PROJ)->type==30);
    CHECK(!lie_glm53_weight(m,46,LIE_GLM53_FFN_NORM));
    uint32_t frontiers[]={1,2,3,4,5,7,8,2047,2048,2049,131071,131072,262144,1048576};
    for (size_t n=0;n<sizeof(frontiers)/sizeof(*frontiers);++n) {
        uint32_t tokens=frontiers[n], chunk=tokens<2048?tokens:2048;
        lie_glm53_state_capacity capacity;
        CHECK(lie_glm53_state_plan(m,tokens,&capacity,&e)==LIE_OK);
        CHECK(capacity.kda_bytes==152633344 && capacity.latent_bytes==(uint64_t)tokens*11264);
        CHECK(capacity.tail_bytes==45056 && capacity.pooled_bytes==(uint64_t)((tokens+3)/4)*2816);
        lie_state_layout s;
        CHECK(lie_glm53_state_describe(m,123,tokens,tokens,chunk,&s,&e)==LIE_OK);
        uint64_t bytes;
        CHECK(lie_state_validate(&s,&bytes)); CHECK(bytes<=capacity.total_bytes);
        CHECK(s.section_count==(tokens>=4?103:92));
        CHECK(s.model_data[4]==tokens/4 && s.model_data[5]==tokens%4);
        CHECK(lie_glm53_state_accept(m,123,tokens,chunk,&s,&e)==LIE_OK);
        CHECK(lie_glm53_state_accept(m,124,tokens,chunk,&s,&e)!=LIE_OK);
        lie_state_layout bad=s; bad.model_data[5]^=1;
        CHECK(lie_glm53_state_accept(m,123,tokens,chunk,&bad,&e)!=LIE_OK);
        bad=s; bad.representation_version=1;
        CHECK(lie_glm53_state_accept(m,123,tokens,chunk,&bad,&e)!=LIE_OK);
        bad=s; bad.sections[2].dtype=LIE_STATE_F16;
        CHECK(lie_glm53_state_accept(m,123,tokens,chunk,&bad,&e)!=LIE_OK);
        bad=s; --bad.section_count;
        CHECK(lie_glm53_state_accept(m,123,tokens,chunk,&bad,&e)!=LIE_OK);
        bad=s; bad.sections[2].layer=45;
        CHECK(lie_glm53_state_accept(m,123,tokens,chunk,&bad,&e)!=LIE_OK);
    }
    lie_glm53_state_capacity untouched={.total_bytes=999};
    CHECK(lie_glm53_state_plan(m,1048577,&untouched,&e)!=LIE_OK && untouched.total_bytes==999);
    lie_state_layout unchanged={.domain=999};
    CHECK(lie_glm53_state_describe(m,1,0,2048,2048,&unchanged,&e)!=LIE_OK && unchanged.domain==999);
    lie_glm53_model_close(&m); lie_glm53_model_close(&m); CHECK(!m);
    puts("GLM5.3 CPU fixture: tensor binding, ownership, capabilities and state frontiers through 1M pass");
    return 0;
}
