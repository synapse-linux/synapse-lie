/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_GRAPH_COMPARISON_H
#define LIE_QUALIFY_HC_GRAPH_COMPARISON_H
#include <stdbool.h>
#include <string.h>

typedef enum {
 LIE_HC_GRAPH_DISTINCT_VARIANTS=0,
 LIE_HC_GRAPH_IDENTICAL_CONTROL=1,
 LIE_HC_GRAPH_FOUR_POINTER_VARIANTS=2
} lie_hc_graph_comparison;

/* Identical names are legal only for an explicit same-operator calibration.
 * Default variant qualification still rejects them before reading the ABI. */
static inline bool lie_hc_graph_comparison_valid(const char *a,const char *b,
 unsigned arguments_a,unsigned arguments_b,bool callback_present,
 lie_hc_graph_comparison comparison) {
 if(!a||!*a||!b||!*b||!callback_present)return false;
 if(comparison==LIE_HC_GRAPH_FOUR_POINTER_VARIANTS)
  return arguments_a==4&&arguments_b==4&&strcmp(a,b)!=0;
 if(arguments_a!=10||
    (arguments_b!=4&&arguments_b!=10))return false;
 if(comparison==LIE_HC_GRAPH_DISTINCT_VARIANTS)return strcmp(a,b)!=0;
 if(comparison==LIE_HC_GRAPH_IDENTICAL_CONTROL)
  return arguments_b==10&&strcmp(a,b)==0;
 return false;
}
#endif
