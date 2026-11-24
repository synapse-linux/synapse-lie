/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_NATIVE_CHAIN_H
#define LIE_QUALIFY_HC_NATIVE_CHAIN_H
#include "hc-register-chain.h"
#include "hc-native-chains-probe.h"
/* Same native geometry in both arms: the original graph argument/lifetime
 * validator applies directly, without rewriting any observed value. */
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_hc_native_chain(const lie_hcr_binding *,bool,void *);
#ifdef __cplusplus
}
#endif
#define LIE_HCR_FIXTURE_LAUNCH lie_qualify_hc_native_chain
#define LIE_HCR_FIXTURE_GRAPH(b,s,a,...) lie_hcr_graph_node(b,s,__VA_ARGS__)
#endif
