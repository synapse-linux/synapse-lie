/* SPDX-License-Identifier: MIT */
#include "hc-up-panel-probe.h"
bool lie_qualify_hcp_pack(const lie_hcp_pack *b,void *stream) {
    return lie_hcp_pack_valid(b) && lie_qualify_hcp_launch_pack(b,stream);
}
bool lie_qualify_hcp_submit(const lie_hcp_binding *b,unsigned variant,void *stream) {
    if (variant>LIE_HCP_SSM_PANEL || !lie_hcp_valid(b)) return false;
    if (variant==LIE_HCP_SSM_PANEL &&
        (b->kind!=LIE_HCP_DEFERRED || b->rows!=2048 || b->inject)) return false;
    return b->kind==LIE_HCP_DEFERRED ?
        lie_qualify_hcp_launch_deferred(b,variant,stream) :
        lie_qualify_hcp_launch_view(b,variant,stream);
}
