/* SPDX-License-Identifier: MIT */
#include "lie/glm53.h"
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
    uint32_t context = 131072;
    if (argc != 2 && argc != 4) {
        fprintf(stderr,"Usage: synapse-lie-glm53-inspect MODEL [--context TOKENS]\n");
        return 1;
    }
    if (argc == 4) {
        char *end;
        errno = 0;
        unsigned long n = strtoul(argv[3],&end,10);
        if (strcmp(argv[2],"--context") || errno || !*argv[3] || *end || !n || n > 1048576) {
            fprintf(stderr,"Invalid context capacity\n");
            return 1;
        }
        context = (uint32_t)n;
    }
    lie_error error = {{0}};
    lie_gguf_catalog *catalog = NULL;
    lie_glm53_model *model = NULL;
    lie_glm53_state_capacity state;
    lie_status status = lie_gguf_catalog_open(argv[1],&catalog,&error);
    if (status == LIE_OK) status = lie_glm53_model_admit(&catalog,&model,&error);
    if (status == LIE_OK) status = lie_glm53_state_plan(model,context,&state,&error);
    if (status == LIE_OK) status = lie_gguf_catalog_check_identity(lie_glm53_model_catalog(model),&error);
    if (status == LIE_OK) {
        const lie_glm53_info *i = lie_glm53_model_info(model);
        const lie_gguf_info *g = lie_gguf_catalog_info(lie_glm53_model_catalog(model));
        printf("{\"schema\":\"synapse-lie.glm53-admission.v1\",\"architecture\":\"glm5-next\","
            "\"catalog_bytes\":%" PRIu64 ",\"data_offset\":%" PRIu64 ",\"tensor_count\":%u,"
            "\"weights_bytes\":%" PRIu64 ",\"text_weights_bytes\":%" PRIu64 ","
            "\"trunk_layers\":%u,\"kda_layers\":%u,\"dsa_layers\":%u,\"mtp_layers\":%u,"
            "\"context_capacity\":%u,\"state_bytes\":%" PRIu64 ","
            "\"kda_bytes\":%" PRIu64 ",\"latent_bytes\":%" PRIu64 ","
            "\"pooled_bytes\":%" PRIu64 ",\"tail_bytes\":%" PRIu64 ","
            "\"token_logits_bytes\":%" PRIu64 ",\"bos\":%u,\"padding\":%u,\"stop_ids\":[%u,%u,%u],"
            "\"tensor_payload_read\":false,\"gpu_access\":false,\"ar_ready\":false,"
            "\"mtp_ready\":false,\"vision_ready\":false,\"memory_fit_verified\":false}\n",
            g->catalog_bytes,g->data_offset,g->tensor_count,i->all_weights_bytes,i->text_weights_bytes,
            i->trunk_layers,i->kda_layers,i->dsa_layers,i->mtp_layers,context,state.total_bytes,
            state.kda_bytes,state.latent_bytes,state.pooled_bytes,state.tail_bytes,state.token_logits_bytes,
            i->bos,i->padding,i->stop[0],i->stop[1],i->stop[2]);
    } else fprintf(stderr,"%s\n",error.message);
    lie_glm53_model_close(&model);
    lie_gguf_catalog_close(&catalog);
    return (int)status;
}
