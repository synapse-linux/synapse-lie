/* SPDX-License-Identifier: MIT */
#include "registry.h"
#include <stdlib.h>
#include <string.h>
bool la_registry_ready(const la_registry *r) {
  return la_extensions_ready(r->extensions) && la_mcp_registry_ready(r->mcp) && la_codemode_ready(r->codemode);
}
unsigned la_registry_timeout(la_registry *r, const char *name) {
  return r->codemode && !strcmp(name,"codemode") ? la_codemode_timeout(r->codemode) :
    la_mcp_registry_has(r->mcp, name) ? la_mcp_registry_timeout(r->mcp, name) : la_extensions_timeout(r->extensions, name);
}
int la_registry_validate(void *opaque, const char *name, json_object *args, la_effect_class *effect, la_error *e) {
  la_registry *r = opaque;
  if (!la_registry_ready(r)) { la_fail(e, "Tool registry is unavailable; start a new invocation explicitly"); return -1; }
  if (r->codemode && !strcmp(name,"codemode")) { *effect = LA_EFFECT_READ; return la_codemode_validate(r->codemode,args,e); }
  return la_mcp_registry_has(r->mcp, name) ? la_mcp_registry_validate(r->mcp, name, args, effect, e) :
    la_extensions_validate(r->extensions, name, args, effect, e);
}
int la_registry_root_validate(void *opaque, const char *name, json_object *args, la_effect_class *effect, la_error *e) {
  la_registry *r = opaque;
  if (!name || (la_codemode_root_only(r->codemode) && strcmp(name,"codemode"))) {
    la_fail(e,"Selected codemode profile permits only codemode as a root tool"); return -1;
  }
  return la_registry_validate(opaque,name,args,effect,e);
}
json_object *la_registry_root_catalog(la_registry *r, la_error *e) {
  json_object *all = la_registry_catalog(r,e);
  if (!all || !la_codemode_root_only(r->codemode)) return all;
  json_object *roots = la_codemode_catalog(r->codemode,e), *nested = json_object_new_array();
  if (!roots || !nested) goto bad;
  for (size_t i = 0; i < json_object_array_length(all); ++i) {
    json_object *fn = NULL;
    json_object_object_get_ex(json_object_array_get_idx(all,i),"function",&fn);
    if (strcmp(la_string(fn,"name"),"codemode")) json_object_array_add(nested,json_object_get(fn));
  }
  json_object *fn = NULL;
  json_object_object_get_ex(json_object_array_get_idx(roots,0),"function",&fn);
  const char *description = la_string(fn,"description");
  static const char note[] = " Nested calls return the called tool's own JSON unchanged. "
    "The outer codemode ok/value envelope does not wrap nested native results. "
    "Use each tool's documented result fields and errors. "
    "Nested tool contracts (metadata, not additional root tools):\n";
  size_t bytes = 0, prefix = strlen(description)+sizeof(note)-1;
  const char *wire = json_object_to_json_string_length(nested,JSON_C_TO_STRING_PLAIN,&bytes);
  if (!wire || prefix > LA_MESSAGE_LIMIT || bytes > LA_MESSAGE_LIMIT-prefix) goto bad;
  char *text = malloc(prefix+bytes+1);
  if (!text) goto bad;
  memcpy(text,description,strlen(description));
  memcpy(text+strlen(description),note,sizeof(note)-1);
  memcpy(text+prefix,wire,bytes+1);
  json_object *documented = json_object_new_string_len(text,(int)(prefix+bytes)); free(text);
  if (!documented) goto bad;
  json_object_object_add(fn,"description",documented);
  json_object_put(nested); json_object_put(all); return roots;
bad:
  json_object_put(nested); json_object_put(roots); json_object_put(all);
  if (!*e->text) la_fail(e,"Cannot project bounded codemode tool documentation");
  return NULL;
}
json_object *la_registry_catalog(la_registry *r, la_error *e) {
  if (!la_registry_ready(r)) { la_fail(e, "Tool registry is unavailable"); return NULL; }
  json_object *all = la_extensions_catalog(r->extensions, e), *mcp = la_mcp_registry_catalog(r->mcp, e);
  if (!all || !mcp) { json_object_put(all); json_object_put(mcp); return NULL; }
  for (size_t i = 0; i < json_object_array_length(mcp); ++i) {
    json_object *tool = json_object_array_get_idx(mcp, i), *function = NULL;
    json_object_object_get_ex(tool, "function", &function);
    const char *name = la_string(function, "name");
    for (size_t j = 0; j < json_object_array_length(all); ++j) {
      json_object *other = NULL; json_object_object_get_ex(json_object_array_get_idx(all, j), "function", &other);
      if (!name || !strcmp(name, la_string(other, "name"))) {
        la_fail(e, "Tool aliases collide in the common registry"); json_object_put(all); json_object_put(mcp); return NULL;
      }
    }
    json_object_array_add(all, json_object_get(tool));
  }
  json_object_put(mcp);
  json_object *code = la_codemode_catalog(r->codemode,e);
  if (!code) { json_object_put(all); return NULL; }
  for (size_t i = 0; i < json_object_array_length(code); ++i) json_object_array_add(all,json_object_get(json_object_array_get_idx(code,i)));
  json_object_put(code); return all;
}
json_object *la_registry_identity(la_registry *r, const char *name, la_error *e) {
  json_object *identity = r->codemode && !strcmp(name,"codemode") ? la_codemode_identity(r->codemode,e) :
    la_mcp_registry_has(r->mcp, name) ? la_mcp_registry_identity(r->mcp, name, e) :
    la_extensions_identity(r->extensions, name, e);
  const char *generation = la_mcp_registry_generation(r->mcp);
  json_object *code = r->codemode ? la_codemode_identity(r->codemode,e) : NULL;
  if (r->codemode && !code) { json_object_put(identity); return NULL; }
  if (!generation && !code) return identity;
  if (!identity) {
    identity = json_object_new_object();
    json_object_object_add(identity, "origin", json_object_new_string("native"));
    json_object_object_add(identity, "name", json_object_new_string(name));
    json_object_object_add(identity, "version", json_object_new_string(LA_VERSION));
  }
  if (generation) json_object_object_add(identity, "mcp_pipeline", json_object_new_string(generation));
  if (code) json_object_object_add(identity,"codemode_pipeline",code);
  return identity;
}
json_object *la_registry_execute(la_registry *r, const la_tool_context *context, const char *name, json_object *args, la_error *e) {
  if (r->codemode && !strcmp(name,"codemode")) {
    json_object *catalog = la_registry_catalog(r,e);
    if (!catalog) return NULL;
    json_object *result = la_codemode_execute(r->codemode,context,args,catalog,e);
    json_object_put(catalog); return result;
  }
  return la_mcp_registry_has(r->mcp, name) ? la_mcp_registry_execute(r->mcp, context, name, args, e) :
    la_extensions_execute(r->extensions, context, name, args, e);
}
