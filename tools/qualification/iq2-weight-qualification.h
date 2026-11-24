/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_IQ2_WEIGHT_PROTOCOL_H
#define LIE_QUALIFY_IQ2_WEIGHT_PROTOCOL_H
#if !defined(LIE_IQ2_WEIGHT_ADDRESS_QUALIFIER) || !LIE_IQ2_WEIGHT_ADDRESS_QUALIFIER
#error "Private same-feature IQ2 address qualification is required"
#endif
#if LIE_IQ2_WEIGHT_ADDRESS_MODE == 1
#define LIE_IQ2_WEIGHT_ENTRY lie_qualify_iq2_weight_global32
#define LIE_IQ2_WEIGHT_OPERATOR "iq2-feature-weight-global32-real"
#define LIE_IQ2_WEIGHT_GRAPH "iq2-feature-weight-global32-real-graph-v1"
#elif LIE_IQ2_WEIGHT_ADDRESS_MODE == 2
#define LIE_IQ2_WEIGHT_ENTRY lie_qualify_iq2_weight_buffer32
#define LIE_IQ2_WEIGHT_OPERATOR "iq2-feature-weight-buffer32-real"
#define LIE_IQ2_WEIGHT_GRAPH "iq2-feature-weight-buffer32-real-graph-v1"
#else
#error "Private IQ2 address qualification needs mode1 or2"
#endif
#endif
