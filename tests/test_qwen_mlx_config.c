/* SPDX-License-Identifier: MIT */
/* Public model configuration metadata, not weights or inference. */
#include "lie/qwen_mlx.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *source;static size_t length;
static void reject(const char *raw) {
    lie_qwen_mlx_config out,expected;memset(&out,0xa5,sizeof(out));expected=out;
    lie_error e={0};lie_status status=lie_qwen_mlx_config_parse(raw,strlen(raw),NULL,0,&out,&e);
    if(status==LIE_OK)fprintf(stderr,"Accepted invalid Qwen config mutation: %s\n",raw);
    assert(status!=LIE_OK);
    assert(!memcmp(&out,&expected,sizeof(out)));
}
static char *replace(const char *old,const char *replacement) {
    const char *at=strstr(source,old);assert(at);
    size_t before=(size_t)(at-source),tail=length-before-strlen(old),size=before+strlen(replacement)+tail;
    char *raw=malloc(size+1);assert(raw);
    memcpy(raw,source,before);memcpy(raw+before,replacement,strlen(replacement));
    memcpy(raw+before+strlen(replacement),at+strlen(old),tail+1);return raw;
}
static void invalid(const char *old,const char *replacement) { char *raw=replace(old,replacement);reject(raw);free(raw); }
int main(int argc,char **argv) {
    assert(argc==2);FILE *file=fopen(argv[1],"rb");assert(file);
    assert(!fseek(file,0,SEEK_END));long end=ftell(file);assert(end>0 && end<65536);length=(size_t)end;
    rewind(file);source=malloc(length+1);assert(source && fread(source,1,length,file)==length);source[length]=0;fclose(file);
    lie_qwen_mlx_config out;lie_error e={0};
    assert(lie_qwen_mlx_config_parse(source,length,NULL,0,&out,&e)==LIE_OK);
    assert(out.hidden==2560 && out.layers==48 && out.vocab==248320 && out.context==262144);
    assert(out.heads==24 && out.kv_heads==2 && out.rotary_dim==64 && out.mrope_sections[0]==11 && out.mrope_sections[2]==10);
    assert(out.mrope_interleaved==1 && fabs(out.rms_epsilon-1e-6)<1e-15 && out.rope_theta==10000000);
    assert(out.layer_types[0]==LIE_QWEN_LINEAR && out.layer_types[3]==LIE_QWEN_ATTENTION);
    assert(out.value_heads==48 && out.key_heads==16 && out.experts==512 && out.top_k==10);
    assert(out.ple_count==1 && out.ple_layers[0]==1 && out.ple_eos==248044 && out.ngram_seed==1234);
    assert(out.eos_count==2 && out.eos[0]==248046 && out.eos[1]==248044);
    assert(out.mtp_layers==1 && out.has_vision && out.vision_depth==27 && out.vision_hidden==1152 && out.bits==4 && out.group_size==32);
    const char *gen="{\"eos_token_id\":[248046,248000]}";
    assert(lie_qwen_mlx_config_parse(source,length,gen,strlen(gen),&out,&e)==LIE_OK && out.eos_count==3 && out.eos[2]==248000);
    gen="{\"eos_token_id\":[300000]}";assert(lie_qwen_mlx_config_parse(source,length,gen,strlen(gen),&out,&e)==LIE_INVALID);
    invalid("\"model_type\": \"qwen4_exp\"","\"model_type\": \"other\"");
    invalid("\"bits\": 4","\"bits\": 8");invalid("\"group_size\": 32","\"group_size\": 64");
    invalid("\"hidden_size\": 2560","\"hidden_size\": 2561");
    invalid("\"hidden_size\": 2560","\"hidden_size\": 2560,\"hidden_size\":2560");
    invalid("\"hidden_size\": 2560","\"hidden_size\": 2560,\"\\u0068idden_size\":2560");
    invalid("\"hidden_size\": 2560","\"hidden_size\": 2560.0");
    invalid("\"num_hidden_layers\": 48","\"num_hidden_layers\": 47");
    invalid("\"linear_attention\"","\"unsupported_attention\"");
    invalid("\"rms_norm_eps\": 1e-06","\"rms_norm_eps\": -1e-06");
    invalid("\"rms_norm_eps\": 1e-06","\"rms_norm_eps\": 1e999");
    invalid("\"rms_norm_eps\": 1e-06","\"rms_norm_eps\": NaN");
    invalid("\"rms_norm_eps\": 1e-06","\"rms_norm_eps\": 01");
    char *rotary=replace("\"partial_rotary_factor\": 0.25","\"partial_rotary_factor\": 0.5");
    assert(lie_qwen_mlx_config_parse(rotary,strlen(rotary),NULL,0,&out,&e)==LIE_OK && out.rotary_dim==64);free(rotary);
    rotary=replace("\"partial_rotary_factor\": 0.25,\n      \"rope_theta\": 10000000","\"partial_rotary_factor\": 0.5,\n      \"rope_theta\": 10000000");
    assert(lie_qwen_mlx_config_parse(rotary,strlen(rotary),NULL,0,&out,&e)==LIE_OK && out.rotary_dim==128);free(rotary);
    invalid("\"mrope_interleaved\": true","\"mrope_interleaved\": 1");
    invalid("\"num_key_value_heads\": 2","\"num_key_value_heads\": 5");
    invalid("\"mtp_num_hidden_layers\": 1","\"mtp_num_hidden_layers\": 2");
    invalid("\"mtp_use_dedicated_embeddings\": false","\"mtp_use_dedicated_embeddings\": true");
    invalid("\"vision_start_token_id\": 248053","\"vision_start_token_id\": 300000");
    invalid("\"eos_token_id\": [","\"eos_token_id\": [300000,");
    invalid("\"model_type\": \"qwen4_exp\"","\"model_type\": \"qwen4_exp\\u0000\"");
    invalid("\"model_type\": \"qwen4_exp\"","\"model_type\": \"\\ud800\"");
    reject("{}");reject("[]");reject("{\"x\":true false}");reject("{\"x\":1.}");reject("{\"x\":1e+}");
    char nested[1024];size_t n=0;memcpy(nested,"{\"x\":",5);n=5;
    for (unsigned i=0;i<34;++i) nested[n++]='[';
    nested[n++]='0';for (unsigned i=0;i<34;++i) nested[n++]=']';nested[n++]='}';nested[n]=0;reject(nested);
    char *large=malloc(12000);assert(large);strcpy(large,"{\"x\":[");n=6;
    for (unsigned i=0;i<4096;++i) { large[n++]='0';large[n++]=','; }
    large[n-1]=']';large[n++]='}';large[n]=0;reject(large);free(large);
    free(source);puts("Qwen MLX metadata geometry, stop IDs, strict JSON and unchanged failure output: PASS (NO INFERENCE)");
    return 0;
}
