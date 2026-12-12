#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Emit a private diagnostic copy of the exact G01 greedy batch adapter."""
import argparse
import hashlib
from pathlib import Path

SOURCE = "d4966e373d46198ca78cfd6150e662d7bd7794212c91f83e6de05d26293ab470"


def instrument(source):
    if hashlib.sha256(source).hexdigest() != SOURCE:
        raise ValueError("unexpected batch source")
    text = source.decode("utf-8")
    start = text.index("        Argmax(logits_of(i),")
    end = text.index("                   error))", start)
    # The pinned adapter reserves one word for the argmax. Its top-k scratch
    # is idle in the greedy branch and is retired on the same stream.
    text = text[:start] + """        static_assert(kMtpCandidates >= 4);
        Argmax(logits_of(i), s_.mtp_argmax, s_.mtp_token, 1, rows, stream_);
        if (!lie_g01_draft_confidence(logits_of(i), s_.mtp_token, rows, table,
                                      s_.mtp_ids, stream_))
          return Fail(error, "invalid confidence witness operands");
        if (table != nullptr)
          RemapDraftIds(s_.mtp_ids, 1, static_cast<std::uint32_t>(prefix), table, stream_);
        if (!Check(hipMemcpyAsync(batch_candidates_host_[i].ids.data(),
                                  s_.mtp_ids, 4 * sizeof(std::int32_t),
                                  hipMemcpyDeviceToHost, stream_),
""" + text[end:]
    insertion = text.index("    if (items[i].output.token != nullptr)", start)
    text = text[:insertion] + r"""    if (items[i].output.candidates == nullptr) {
      const auto& ids = batch_candidates_host_[i].ids;
      const auto rows = rows_of(i);
      if (ids[2] < 0 || static_cast<std::uint32_t>(ids[2]) >= rows ||
          ids[0] != ids[3] || ids[0] < 0 || static_cast<std::size_t>(ids[0]) >= vocab ||
          ids[1] <= 0 || ids[1] > 0x3f800000)
        return Fail(error, "bad draft probability or vocabulary remap");
      std::fprintf(stderr, "G01_CONFIDENCE %u %u %u %u %d %d %u\n",
          static_cast<unsigned>(n), static_cast<unsigned>(i),
          static_cast<unsigned>(items[i].session->position_), rows, ids[2], ids[0],
          static_cast<unsigned>(ids[1]));
    }
""" + text[insertion:]
    return '#include "confidence.h"\n' + text


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    changed = instrument(args.original.read_bytes())
    with args.destination.open("x", encoding="utf-8") as f:
        f.write(changed)
