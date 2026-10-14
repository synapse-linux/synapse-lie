/* SPDX-License-Identifier: MIT */
/* Explicit metadata-only checkpoint probe; not registered as a CTest. */
#include "lie/weights.h"
#include "lie/qwen_mlx.h"
#include <inttypes.h>
#include <stdio.h>
int main(int argc,char **argv) {
    if (argc!=2) { fputs("Usage: check-weight-index MODEL_DIRECTORY\n",stderr);return 2; }
    lie_weight_index *idx=NULL;lie_error e={0};
    lie_status status=lie_weight_index_open(argv[1],&idx,&e);
    if (status!=LIE_OK) { fprintf(stderr,"Checkpoint index refused: %s\n",e.message);return 1; }
    lie_weight_index_stats s=lie_weight_index_get_stats(idx);
    lie_qwen_mlx_config config;
    status=lie_qwen_mlx_config_load(idx,&config,&e);
    if (status!=LIE_OK) { fprintf(stderr,"Qwen configuration refused: %s\n",e.message);lie_weight_index_close(&idx);return 1; }
    printf("{\"shards\":%u,\"tensors\":%u,\"index_bytes\":%"PRIu64",\"header_bytes\":%"PRIu64",\"tensor_bytes\":%"PRIu64",\"payload_read\":false,\"hidden\":%u,\"layers\":%u,\"context\":%u,\"rotary_dim\":%u,\"mtp_layers\":%u,\"vision_depth\":%u,\"eos_count\":%u}\n",
           s.shards,s.tensors,s.index_bytes,s.header_bytes,s.payload_bytes,config.hidden,config.layers,config.context,config.rotary_dim,config.mtp_layers,config.vision_depth,config.eos_count);
    lie_weight_index_close(&idx);
    return 0;
}
