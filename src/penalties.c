/* SPDX-License-Identifier: MIT */
#include "lie/penalties.h"
#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
void lie_penalty_options_init(lie_penalty_options *o) {
  if (!o) return;
  *o = (lie_penalty_options){.repeat_penalty=1, .repeat_last_n=64,
                            .breaker_count=4, .breakers={"\n",":","\"","*"}};
  lie_dry_options_init(&o->dry);
}
static int overlay(lie_penalty_options *o, const lie_penalty_options *r) {
  if (!r) return 1;
  if (r->set & ~LIE_PENALTY_ALL) return 0;
  if (r->set & LIE_PENALTY_REPEAT) o->repeat_penalty=r->repeat_penalty;
  if (r->set & LIE_PENALTY_LAST_N) o->repeat_last_n=r->repeat_last_n;
  if (r->set & LIE_PENALTY_DRY_MULTIPLIER) o->dry.multiplier=r->dry.multiplier;
  if (r->set & LIE_PENALTY_DRY_BASE) o->dry.base=r->dry.base;
  if (r->set & LIE_PENALTY_DRY_ALLOWED) o->dry.allowed_length=r->dry.allowed_length;
  if (r->set & LIE_PENALTY_DRY_LAST_N) o->dry.penalty_last_n=r->dry.penalty_last_n;
  if (r->set & LIE_PENALTY_DRY_BREAKERS) {
    o->breaker_count=r->breaker_count;
    memcpy(o->breakers,r->breakers,sizeof(o->breakers));
  }
  o->set |= r->set;
  return 1;
}
int lie_penalty_options_resolve(const lie_penalty_options *d,
                               const lie_penalty_options *r,
                               lie_penalty_options *out) {
  if (!out) return 0;
  lie_penalty_options o; lie_penalty_options_init(&o);
  if (!overlay(&o,d) || !overlay(&o,r) ||
      !isfinite(o.repeat_penalty) || o.repeat_penalty<=0 ||
      !isfinite(1.0f/o.repeat_penalty) ||
      o.repeat_last_n>LIE_PENALTY_WINDOW_MAX ||
      !lie_dry_options_valid(&o.dry) ||
      o.dry.allowed_length>LIE_PENALTY_WINDOW_MAX ||
      o.dry.penalty_last_n>LIE_PENALTY_WINDOW_MAX ||
      o.breaker_count>LIE_DRY_BREAKERS_MAX) return 0;
  for (uint32_t i=0;i<o.breaker_count;++i)
    if (!memchr(o.breakers[i],0,sizeof(o.breakers[i])) || !o.breakers[i][0]) return 0;
  *out=o;
  return 1;
}
int lie_penalty_options_valid(const lie_penalty_options *o) {
  lie_penalty_options resolved;
  return o && lie_penalty_options_resolve(NULL,o,&resolved);
}
static int real(const char *s, float *value) {
  if (!s || !*s || *s==' ' || *s=='\t' || *s=='\n') return 0;
  char *end; errno=0; float x=strtof(s,&end);
  if (errno || *end || !isfinite(x)) return 0;
  *value=x; return 1;
}
static int integer(const char *s, uint32_t *value) {
  if (!s || !*s) return 0;
  uint32_t n=0;
  for (;*s;++s) {
    if (*s<'0' || *s>'9' || n>(LIE_PENALTY_WINDOW_MAX-(unsigned)(*s-'0'))/10) return 0;
    n=n*10+(unsigned)(*s-'0');
  }
  *value=n; return 1;
}
int lie_penalty_cli(lie_penalty_options *target, double *frequency, double *presence,
                    const char *flag, const char *value) {
  if (!target || !flag) return -1;
  lie_penalty_options o=*target;
  uint32_t bit=0; int good=0;
  if (!strcmp(flag,"--repeat-penalty")) {bit=LIE_PENALTY_REPEAT;good=real(value,&o.repeat_penalty);}
  else if (!strcmp(flag,"--repeat-last-n")) {bit=LIE_PENALTY_LAST_N;good=integer(value,&o.repeat_last_n);}
  else if (!strcmp(flag,"--dry-multiplier")) {bit=LIE_PENALTY_DRY_MULTIPLIER;good=real(value,&o.dry.multiplier);}
  else if (!strcmp(flag,"--dry-base")) {bit=LIE_PENALTY_DRY_BASE;good=real(value,&o.dry.base);}
  else if (!strcmp(flag,"--dry-allowed-length")) {bit=LIE_PENALTY_DRY_ALLOWED;good=integer(value,&o.dry.allowed_length);}
  else if (!strcmp(flag,"--dry-penalty-last-n")) {bit=LIE_PENALTY_DRY_LAST_N;good=integer(value,&o.dry.penalty_last_n);}
  else if (!strcmp(flag,"--dry-sequence-breaker")) {
    bit=LIE_PENALTY_DRY_BREAKERS;
    if (!(o.set&bit)) {o.breaker_count=0;memset(o.breakers,0,sizeof(o.breakers));}
    if (!value || !*value || strlen(value)>LIE_DRY_BREAKER_BYTES) return -1;
    if (!strcmp(value,"none")) {o.breaker_count=0;memset(o.breakers,0,sizeof(o.breakers));}
    else {
      if (o.breaker_count==LIE_DRY_BREAKERS_MAX) return -1;
      strcpy(o.breakers[o.breaker_count++],value);
    }
    good=1;
  } else if (!strcmp(flag,"--frequency-penalty") || !strcmp(flag,"--presence-penalty")) {
    float x;
    if (!frequency || !presence || !real(value,&x) || fabsf(x)>2) return -1;
    if (!strcmp(flag,"--frequency-penalty")) {*frequency=x;target->set|=LIE_PENALTY_FREQUENCY;}
    else {*presence=x;target->set|=LIE_PENALTY_PRESENCE;}
    return 1;
  } else return 0;
  o.set|=bit;
  if (!good || !lie_penalty_options_valid(&o)) return -1;
  *target=o; return 1;
}
const char *lie_penalty_cli_help(void) {
  return "  --repeat-penalty N          Repetition penalty (default 1, disabled)\n"
         "  --repeat-last-n N           Repetition window (default 64; 0 disables)\n"
         "  --frequency-penalty N       Generated-token frequency penalty (default 0)\n"
         "  --presence-penalty N        Generated-token presence penalty (default 0)\n"
         "  --dry-multiplier N          DRY strength (default 0, disabled)\n"
         "  --dry-base N                DRY exponential base (default 1.75, minimum 1)\n"
         "  --dry-allowed-length N      Unpenalized sequence length (default 2)\n"
         "  --dry-penalty-last-n N      DRY window (default 64; 0 disables)\n"
         "  --dry-sequence-breaker STR  Repeatable; first replaces defaults, none clears\n"
         "  Windows: 0..1048576; frequency/presence: -2..2. Default breakers: newline, colon, quote, asterisk.";
}
