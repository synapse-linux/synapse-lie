/* SPDX-License-Identifier: MIT */
#include "lie/glm53_tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
    int special=argc==4 && !strcmp(argv[2],"--special");
    if (argc!=3 && !special) {
        fprintf(stderr,"Usage: synapse-lie-glm53-tokenize MODEL [--special] TEXT\n"); return 1;
    }
    lie_error error={{0}};
    lie_gguf_catalog *catalog=NULL; lie_glm53_tokenizer *tok=NULL;
    lie_status s=lie_gguf_catalog_open(argv[1],&catalog,&error);
    if (s==LIE_OK) s=lie_glm53_tokenizer_open(catalog,&tok,&error);
    if (s==LIE_OK) s=lie_gguf_catalog_check_identity(catalog,&error);
    lie_gguf_catalog_close(&catalog);
    size_t count=0; int32_t *ids=NULL;
    const char *text=argv[argc-1];
    if (s==LIE_OK) s=lie_glm53_tokenize(tok,text,strlen(text),special,NULL,0,&count,&error);
    if (s==LIE_BUFFER_SMALL) {
        ids=malloc(count*sizeof(*ids));
        s=ids ? lie_glm53_tokenize(tok,text,strlen(text),special,ids,count,&count,&error) : LIE_RESOURCE_LIMIT;
    }
    if (s==LIE_OK) {
        printf("{\"special\":%s,\"tokens\":[",special?"true":"false");
        for (size_t i=0; i<count; ++i) printf("%s%d",i?",":"",ids[i]);
        printf("],\"decoded_hex\":\"");
        for (size_t i=0; i<count; ++i) {
            size_t n=0;
            s=lie_glm53_token_bytes(tok,ids[i],NULL,0,&n,&error);
            unsigned char *bytes=malloc(n?n:1);
            if (!bytes) { s=LIE_RESOURCE_LIMIT; break; }
            s=lie_glm53_token_bytes(tok,ids[i],bytes,n,&n,&error);
            if (s==LIE_OK) for (size_t j=0; j<n; ++j) printf("%02x",bytes[j]);
            free(bytes); if (s!=LIE_OK) break;
        }
        printf("\",\"model_forward\":false}\n");
    }
    if (s!=LIE_OK) fprintf(stderr,"%s\n",error.message);
    free(ids); lie_glm53_tokenizer_close(&tok); return (int)s;
}
