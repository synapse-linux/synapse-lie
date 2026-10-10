/* SPDX-License-Identifier: MIT */
#include <Python.h>
#include "lie/tensorfold_path.h"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct lie_tensorfold_path { pthread_t owner;PyObject *engine,*loan;unsigned failed; };
static unsigned initialized;
static lie_status fail(lie_error *e,lie_status r,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return r; }
static lie_status python_error(lie_tensorfold_path *p,lie_error *e) {
    PyObject *type=NULL,*value=NULL,*trace=NULL;PyErr_Fetch(&type,&value,&trace);PyErr_NormalizeException(&type,&value,&trace);
    PyObject *text=value?PyObject_Str(value):NULL;const char *s=text?PyUnicode_AsUTF8(text):NULL;
    lie_status r=fail(e,LIE_BACKEND_FAILED,s?s:"TensorFold Python operation failed");
    Py_XDECREF(text);Py_XDECREF(type);Py_XDECREF(value);Py_XDECREF(trace);PyErr_Clear();if(p)p->failed=1;return r;
}
static lie_status owner(lie_tensorfold_path *p,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing complete-path engine");
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Complete-path engine belongs to another thread");
    return p->failed?fail(e,LIE_BACKEND_FAILED,"Complete-path engine failed"):LIE_OK;
}
static lie_status loan(lie_tensorfold_path *p,PyObject *value,const char **out,size_t *bytes,lie_error *e) {
    if(!value)return python_error(p,e);
    Py_ssize_t n=0;const char *text=PyUnicode_AsUTF8AndSize(value,&n);
    if(!text || n<0 || n>8*1024*1024) { Py_DECREF(value);return python_error(p,e); }
    Py_XDECREF(p->loan);p->loan=value;*out=text;*bytes=(size_t)n;return LIE_OK;
}
lie_status lie_tensorfold_path_open(const lie_tensorfold_path_options *o,lie_tensorfold_path **out,lie_error *e) {
    if(!o || !out || *out || !o->root || o->root[0]!='/' || !o->model || o->model[0]!='/' || !o->context ||
       !o->slots || o->slots>8 || o->depth>15 || !isfinite(o->confidence) || o->confidence<0 || o->confidence>1 || !o->kv ||
       o->vision>1 || (o->vision && o->slots<2) || (o->source_root && o->source_root[0]!='/') ||
       (o->version && strcmp(o->version,"v0.6.1") && strcmp(o->version,"v0.3.6.3")))
        return fail(e,LIE_INVALID,"Invalid complete-path options");
    if(initialized || Py_IsInitialized())return fail(e,LIE_UNSUPPORTED,"Complete-path engine is process-lifetime only");
    lie_tensorfold_path *p=calloc(1,sizeof(*p));if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate complete-path binding");
    p->owner=pthread_self();*out=p;initialized=1;
    PyConfig config;PyConfig_InitPythonConfig(&config);config.install_signal_handlers=0;config.parse_argv=0;config.write_bytecode=0;
    PyStatus status=Py_InitializeFromConfig(&config);PyConfig_Clear(&config);
    if(PyStatus_Exception(status)) { p->failed=1;return fail(e,LIE_BACKEND_FAILED,"Cannot initialize Python embedding runtime"); }
    PyObject *directory=PyUnicode_FromFormat("%s/adapters/tensorfold",o->root);
    if(!directory || PyList_Insert(PySys_GetObject("path"),0,directory)<0) { Py_XDECREF(directory);return python_error(p,e); }Py_DECREF(directory);
    PyObject *module=PyImport_ImportModule("lie_tensorfold_path");if(!module)return python_error(p,e);
    PyObject *type=PyObject_GetAttrString(module,"PathEngine");Py_DECREF(module);if(!type)return python_error(p,e);
    p->engine=PyObject_CallFunction(type,"ssIIIdssIs",o->root,o->model,o->context,o->slots,o->depth,o->confidence,o->kv,
                                    o->version?o->version:"v0.6.1",o->vision,o->source_root?o->source_root:o->root);Py_DECREF(type);
    return p->engine?LIE_OK:python_error(p,e);
}
lie_status lie_tensorfold_path_header(lie_tensorfold_path *p,const char **out,size_t *n,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;if(!out || !n)return fail(e,LIE_INVALID,"Missing complete-path header destination");
    return loan(p,PyObject_GetAttrString(p->engine,"header"),out,n,e);
}
lie_status lie_tensorfold_path_enable_reactive(lie_tensorfold_path *p,const char *library,uint64_t credit,uint32_t hold,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(!library || library[0]!='/' || credit>64 || hold>60000 || (!credit && !hold))return fail(e,LIE_INVALID,"Invalid reactive core profile");
    PyObject *result=PyObject_CallMethod(p->engine,"enable_reactive","sKI",library,(unsigned long long)credit,hold);
    if(!result)return python_error(p,e);
    Py_DECREF(result);return LIE_OK;
}
lie_status lie_tensorfold_path_run(lie_tensorfold_path *p,const int32_t *ids,uint32_t n,uint32_t count,uint32_t concurrency,
                                   const lie_sampling *s,uint32_t draft,const char **out,size_t *bytes,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(!ids || !n || !count || !concurrency || !s || !out || !bytes || draft>1 || !isfinite(s->temperature) ||
       !isfinite(s->top_p) || s->top_p<0 || s->top_p>1)return fail(e,LIE_INVALID,"Invalid complete-path request");
    PyObject *prompt=PyList_New(n);if(!prompt)return python_error(p,e);
    for(uint32_t i=0;i<n;++i) {
        if(ids[i]<0) { Py_DECREF(prompt);return fail(e,LIE_INVALID,"Invalid physical token ID"); }
        PyObject *v=PyLong_FromLong(ids[i]);if(!v) { Py_DECREF(prompt);return python_error(p,e); }PyList_SET_ITEM(prompt,i,v);
    }
    PyObject *result=PyObject_CallMethod(p->engine,"run","OIIdIdKI",prompt,count,concurrency,s->temperature,s->top_k,s->top_p,
                                        (unsigned long long)s->seed,draft);Py_DECREF(prompt);return loan(p,result,out,bytes,e);
}
lie_status lie_tensorfold_path_close(lie_tensorfold_path **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing complete-path destination");
    lie_tensorfold_path *p=*out;if(!p)return LIE_OK;
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Complete-path engine belongs to another thread");
    Py_XDECREF(p->loan);p->loan=NULL;
    /* Keep the upstream worker's borrowed engine alive until process exit. */
    free(p);*out=NULL;return LIE_OK;
}
