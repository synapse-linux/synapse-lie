/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_TMUX_H
#define LIE_AGENT_TMUX_H
#include "agent.h"
typedef struct {
  char binary[LA_PATH_LIMIT], socket[108], config[LA_PATH_LIMIT], executable[LA_PATH_LIMIT];
} la_tmux;
int la_tmux_init(la_tmux *, const char *root, la_error *);
int la_tmux_start(la_tmux *, const char *root, const char *id, const char *cwd,
                   const char *old_pane, la_error *);
int la_tmux_clients(la_tmux *, const char *id);
int la_tmux_remove(la_tmux *, const char *id, const char *pane, bool apply, la_error *);
int la_tmux_attach(la_tmux *, const char *root, const char *id, const char *cwd,
                    bool take_control, bool internal, la_error *);
#endif
