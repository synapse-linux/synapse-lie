#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate a private, host-only C1 diagnostic from a matching local build."""
import argparse
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
BASE = "41dc051f6c2cba2d72f0b1dd498d84cd6f5d67fd"


def sub(text, needle, replacement, times=1):
    if text.count(needle) != times:
        raise ValueError(f"unexpected source shape for {needle!r}")
    return text.replace(needle, replacement)


def owner():
    text = (REPO / "src/gpu_resources.c").read_text()
    text = sub(text, "    size_t bytes;", "    size_t bytes;\n    context_span pages;")
    text = sub(text, "    uint32_t scopes;", """    uint32_t scopes;
    bool pending_growth;
    size_t page_arrays, page_bytes, first_bytes, high_water;""")
    text = sub(text, "static lie_status take(lie_gpu_resources *r,const lie_gpu_resource_request *q,void **out,lie_error *e)",
               "static lie_status take(lie_gpu_resources *r,const lie_gpu_resource_request *q,void **out,lie_error *e,size_t first)")
    for request in ("q", "&q"):
        text = sub(text, f"rc=take(r,{request},out,e)", f"rc=take(r,{request},out,e,0)")
    text = sub(text, "rc=r->ops.allocate(", """rc=first?reserve_context(&n->pages,first,q->bytes,r->info.stream,&n->address,e):
        r->ops.allocate(""")
    # Keep logical admission and accounting, restrict public zero/validate to mapped bytes.
    text = sub(text, "n->bytes-", "visible(&n->pages,n->bytes)-", 2)
    text = sub(text, "<=n->bytes&&", "<=visible(&n->pages,n->bytes)&&", 2)
    text = sub(text, "rc=r->ops.release(", """rc=n->pages.first?retire_context(&n->pages,n->address,e):
        r->ops.release(""")
    return sub(text, "    lie_host_allocator allocator=r->options.allocator;", r'''    if(r->page_arrays)
        fprintf(stderr,"G01_CONTEXT arrays=%zu logical=%zu first=%zu high=%zu grown=%d\n",
            r->page_arrays,r->page_bytes,r->first_bytes,r->high_water,!r->pending_growth);
    lie_host_allocator allocator=r->options.allocator;''')


BRIDGE = '''#include "context.h"
#include <string>
static bool G01Cover(lie_gpu_resources *owner, size_t end, std::string *error) {
    lie_error detail{};
    if (g01_context_cover(owner, end, &detail) == LIE_OK) return true;
    if (error) *error = detail.message;
    return false;
}
'''


def executor(source):
    text = sub(source, "using ::lie::hip_resources::Alloc;", """using ::lie::hip_resources::Alloc;
template<class T> T *G01Array(bool deferred, size_t width, lie_gpu_resources *owner,
                             size_t count, std::string *error, size_t *charged) {
    if (!deferred) return Alloc<T>(owner, count, error, charged);
    lie_error detail{};
    void *p = nullptr;
    if (count > SIZE_MAX / sizeof(T) ||
        g01_context_take(owner, width, count * sizeof(T), &p, &detail) != LIE_OK) {
        if (error) *error = detail.message;
        return nullptr;
    }
    *charged += count * sizeof(T);
    return static_cast<T *>(p);
}""")
    marker = "  auto* a = s->resources_;"
    text = sub(text, marker, marker + """
  const char* setting = std::getenv("LIE_DIAG_Q4_CONTEXT_PAGES");
  const bool deferred = setting && std::strcmp(setting, "1") == 0;
  if (deferred && (max_context != G01_CAPACITY || options_.max_batch > 2048 ||
                   c.num_layers != 48 || c.compress_ratio != 4 ||
                   c.AttentionKvDim() != 512 || c.indexer_head_dim != 128)) {
    AssignError(error_msg, "G01 unexpected session geometry");
    return false;
  }""")
    text = sub(text, "Alloc<__half>(a, static_cast<std::size_t>(max_context) * kv_row,",
               "G01Array<__half>(deferred,G01_KV,a, static_cast<std::size_t>(max_context) * kv_row,", 4)
    for name in ("at.index_k = ", "s->mtp_.index_k =\n        "):
        text = sub(text, name+"Alloc<float>(", name+"G01Array<float>(deferred,G01_INDEX,")
    for marker, frontier in (
        ("  // Single-session graphs capture the original device addresses.", "start_pos + n"),
        ('  ++session.mutation_epoch_;\n  std::copy(tokens.begin(), tokens.end(), tokens_host_);', "pos + n"),
        ("  if (layout.empty())\n    session.ConfigureVision(nullptr, nullptr, stream_);", "h.position"),
    ):
        text = sub(text, marker, f"  if (!G01Cover(session.resources_, {frontier}, error_msg)) return false;\n"+marker)
    return BRIDGE + text


def batch(source):
    for message, pos in (("invalid MTP body request", "mtp_.position"),
                         ("invalid session or chain in decode batch", "position_")):
        marker = f'      return Fail(error, "{message}");\n    }}'
        source = sub(source, marker, marker + f"""
    if (!G01Cover(item.session->resources_, item.session->{pos} + item.tokens.size(), error))
      return false;""")
    return BRIDGE + source


def generate(directory, provider):
    directory.mkdir(exist_ok=True, parents=True)
    (directory / "owner.inc").write_text(owner())
    if not provider:
        return
    for name, transform in (("executor.cpp", executor), ("batch.cpp", batch)):
        source = (provider / "src/models/qwen38_flash_next/kernels/rocm" / name).read_text()
        (directory / name).write_text(transform(source))
    access = (REPO / "adapters/gufo-state/access.hpp").read_text()
    marker = "    if(!restore && !FlushRecurrentPair(d,error))return LIE_BACKEND_FAILED;"
    access = sub(access, marker, marker+"""
    if (cancelled.load()) return LIE_CANCELLED;
    if (!G01Cover(d.resources_,layout.token_count,&error)) return LIE_BACKEND_FAILED;""")
    (directory / "access.hpp").write_text(access)
    gufo = subprocess.check_output(["git", "show", BASE+":adapters/gufo.cpp"], cwd=REPO, text=True)
    (directory / "gufo.cpp").write_text(BRIDGE+sub(gufo, '"gufo-state/access.hpp"', '"access.hpp"'))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--provider", type=Path)
    args = parser.parse_args()
    generate(args.out, args.provider)
