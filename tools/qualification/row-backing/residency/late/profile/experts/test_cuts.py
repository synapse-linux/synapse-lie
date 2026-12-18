# SPDX-License-Identifier: MIT
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from capture import unpack
import workspace as ws


def sample(wide):
    record = [struct.pack("<10i", *range(10)), (b"a"*64 + b"\0") * 30]
    for size, fmt, enabled in ((2560, "f", True), (2560, "e", wide),
                               (19200, "f", not wide), (6400, "e", wide),
                               (25600, "f", True)):
        record.append(struct.pack("<" + fmt, float(enabled)) * size)
    return b"".join(record)


class Sample(unittest.TestCase):
    def test_two_layouts(self):
        for wide in (False, True):
            raw = sample(wide)
            self.assertEqual(len(raw), 209350)
            result = unpack(raw, wide)
            self.assertEqual(result["ids"], tuple(range(10)))
            self.assertEqual(result["hashes"], ["a"*64] * 30)
            self.assertEqual(result["middle"][0], float(not wide))

    def test_corruption(self):
        raw = sample(False)
        for data in (raw[0:4] + raw, raw[:-1], raw[:4]*2 + raw[8:],
                     raw[:40] + b"!" + raw[41:], raw[:-4] + struct.pack("<f", float("nan")),
                     sample(True)):
            with self.assertRaises((ValueError, struct.error)):
                unpack(data, False)

    def test_temporary_limits(self):
        files = {f: 0 for f in ws.EXPORT}
        files["bench"] = ws.ACTIVE - ws.RETAINED
        files["log"] = ws.RETAINED
        self.assertEqual(ws.export_sizes(files), (ws.ACTIVE, ws.RETAINED))
        for bad in (dict(files, log=ws.RETAINED+1, bench=0),
                    dict(files, bench=ws.ACTIVE), dict(files, log=-1), {}):
            with self.assertRaises(ValueError):
                ws.export_sizes(bad)

    def test_no_extra_window(self):
        policy = dict(reconciled_bytes=ws.INVENTORY, export=list(ws.EXPORT),
                      max_run_bytes=ws.ACTIVE, retained_bytes=ws.RETAINED,
                      min_free_bytes=300 << 30, stores=0, ssd_max_bytes=0,
                      profiler_scratch_bytes=0, campaign_limit_bytes=28 << 30)
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / ws.LABEL
            with patch("halo_storage.campaign_inventory", return_value=ws.INVENTORY), \
                    patch("halo_storage.os.statvfs") as mock:
                mock.return_value.f_bavail = (300 << 30) + ws.ACTIVE
                mock.return_value.f_frsize = 1
                self.assertEqual(ws.admission(root, policy)["campaign_bytes"], ws.INVENTORY)
                with self.assertRaises(ValueError):
                    ws.admission(root.with_name("g01-another"), policy)
                with self.assertRaises(ValueError):
                    ws.admission(root, dict(policy, export=["bench"]))
                mock.return_value.f_bavail -= 1
                with self.assertRaises(ValueError):
                    ws.admission(root, policy)
            with self.assertRaises(ValueError):
                ws.admission(root, policy)


if __name__ == "__main__":
    unittest.main()
