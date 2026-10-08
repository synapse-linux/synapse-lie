/* SPDX-License-Identifier: MIT */
#ifndef LIE_ARTIFACT_SHA256_H
#define LIE_ARTIFACT_SHA256_H
#include <stddef.h>
#include <stdint.h>
/* Independent SHA-256 for bounded artifact/metadata identity, not model hashing. */
typedef struct {uint32_t words[8];uint64_t bytes;unsigned char block[64];size_t used;} lie_artifact_sha256;
void lie_artifact_sha256_init(lie_artifact_sha256 *);
void lie_artifact_sha256_update(lie_artifact_sha256 *,const void *,size_t);
void lie_artifact_sha256_finish(lie_artifact_sha256 *,char [65]);
#endif
