# SPDX-License-Identifier: MIT
"""Counterexamples for selector isolation, paired controls and link verification."""
import struct
import unittest

import c8_integrated as spec
from c8_integrated_result import order, summary, table
from c8_integrated_images import compare_sections, sections


def trials():
    result = []
    for name in order(spec.ORDERS):
        arm = name.split("-")[1]
        ar = arm.startswith("ar")
        tg = 4000 if ar else 4200
        result.append(dict(name=name, arm=arm, service_ns=tg, executor_calls=132 if ar else 97,
                           accepted=0 if ar else 256, drafted=0 if ar else 500,
                           calls_by_user=[128 if ar else 96]*8,
                           ns=dict(wall=9000, prefill=4000, decode=tg)))
    return result


def source():
    work = []
    for kind in ("bench", "probe"):
        work.append(dict(argv=[kind, "--build-info"], name="preflight-"+kind))
        for mode in ("ar", "both"):
            i = int(kind == "bench")
            args = [kind, "--tokens-file", "/a/old/tokens.json", "--output", "/a/old/r"]
            if mode != "ar":
                args.append("--mtp")
            env = {spec.PAIR: str(int(mode == "both")), spec.PACKED: str(int(mode == "both")),
                   spec.WITNESS: str(1-i), **dict.fromkeys(spec.PROMPT, "1"), "OTHER": "unchanged"}
            work.append(dict(argv=args, name=f"q2-{mode}-{i}-{kind}", env=env))
    return dict(work=work, label="old")


ASSETS = {kind: dict(path="/a/new/"+kind) for kind in ("bench", "probe")}


class Integrated(unittest.TestCase):
    def test_only_selectors_removed(self):
        old = source()
        cmd = spec.commands(old, ASSETS)
        self.assertEqual(source(), old)
        self.assertEqual([s["name"] for s in cmd[6:]], order(spec.ORDERS))
        for i, step in enumerate(cmd[2:]):
            _, arm, _, kind = step["name"].split("-")
            self.assertEqual(step["argv"][0], ASSETS[kind]["path"])
            self.assertEqual("--mtp" in step["argv"], arm.startswith("mtp"))
            self.assertEqual(step["env"][spec.WITNESS], str(int(i < 4)))
            for key in (*spec.PROMPT, spec.PAIR, spec.PACKED):
                self.assertEqual(key in step["env"], arm.endswith("explicit"))
            self.assertEqual(step["env"]["OTHER"], "unchanged")

    def test_false_reference(self):
        old = source()
        old["work"][2]["env"][spec.PAIR] = "0"
        with self.assertRaises(ValueError):
            spec.commands(old, ASSETS)

    def test_probe_cannot_count_as_timing(self):
        sample = trials()
        sample[0]["name"] = "q2-ar-0-probe"
        with self.assertRaises(ValueError):
            summary(sample)
        with self.assertRaises(ValueError):
            order(("ABCD", "BCDA", "CDAB", "DABC"))

    def test_ar_accepted_draft(self):
        rows = trials()
        ar = next(s for s in rows if s["arm"] == "arexplicit")
        ar["drafted"] = 1
        with self.assertRaises(ValueError):
            summary(rows)

    def test_phase_specific(self):
        rows = trials()
        for row in rows:
            if row["arm"] == "mtp":
                row["ns"].update(prefill=4060, decode=4000)
        data = summary(rows)
        self.assertEqual(len(table(data).splitlines()), 6)
        self.assertTrue(data["effects"]["mtp"]["prefill"]["loss"])
        self.assertEqual(data["effects"]["mtp"]["decode"]["wins"], 4)
        self.assertFalse(data["effects"]["ar"]["decode"]["loss"])
        self.assertEqual(data["automatic_mtp_vs_ar"]["decode"]["pooled_pct"], 0)


def fixture(cuid=b"a1"):
    raw = b"\0__hip_cuid_" + cuid + b"\0entry\0"
    dynamic = struct.pack("<QQ", 10, len(raw))
    bindings = struct.pack("<IBBHQQ", raw.index(b"entry"), 1, 0, 3, 5, 6)
    return {k: (2, 0, len(v), v) for k, v in
            {".dynstr": raw, ".dynamic": dynamic, ".dynsym": bindings, ".text": b"kernel",
             ".note": b"amdgpu", ".rodata": b"weights", ".hash": b"", ".gnu.hash": b""}.items()}


class LinkChecks(unittest.TestCase):
    def test_rebuilt_identifier(self):
        self.assertIn(".text", compare_sections(fixture(), fixture(b"cde1")))

    def test_code_data_and_bindings(self):
        for key in (".text", ".rodata", ".note", ".dynsym", ".dynamic", ".dynstr"):
            with self.subTest(key=key):
                altered = fixture()
                flags, addr, n, data = altered[key]
                i = n-2
                altered[key] = (flags, addr, n, data[:i]+bytes([data[i]^1])+data[i+1:])
                with self.assertRaises(ValueError):
                    compare_sections(fixture(), altered)

    def test_address_change(self):
        changed = fixture()
        changed[".text"] = (2, 42, 6, b"kernel")
        with self.assertRaises(ValueError):
            compare_sections(fixture(), changed)

    def test_truncation(self):
        for data in (b"", b"\x7fELF\x02\x01", bytes(64)):
            with self.assertRaises(ValueError):
                sections(data)
