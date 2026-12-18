# SPDX-License-Identifier: MIT
"""Local checks for the Halo C8 client and dispatch reconciliation."""
import json
from unittest import TestCase
from unittest.mock import patch

import hc_task_client as client
from hc_task_gate import hc_trace, inputs, oracle, score


class TaskGateTest(TestCase):
    def test_prompts(self):
        first, second = inputs()
        self.assertEqual(len(first), 8)
        self.assertEqual(len(second), 8)
        self.assertEqual(set(first) | set(second), set(oracle()))
        for task, result in oracle().items():
            self.assertEqual(score(json.dumps(result), result), "pass")
            self.assertNotEqual(score("[]", result), "pass")
            self.assertEqual(len((first | second)[task]["messages"]), 1 if task in first else 3)

    def test_client_preserves_user_assignment(self):
        with patch.object(client, "request", side_effect=lambda port, req: req["messages"]):
            for batch in inputs():
                self.assertEqual(client.cohort(0, batch), {k: v["messages"] for k, v in batch.items()})

    def test_packed_geometry(self):
        rows = [dict(Kind="KERNEL_DISPATCH", Dispatch_Id=2*i+1, Start_Timestamp=i+1,
                     End_Timestamp=i+2, Workgroup_Size_X=128, Workgroup_Size_Y=1, Workgroup_Size_Z=1,
                     Grid_Size_X=327680, Grid_Size_Y=1+i//97, Grid_Size_Z=1,
                     Kernel_Name="void lie::qwen_hip::small::HcF16Batch8PackedKernel<10240u, 320u, true>()")
                for i in range(194)]
        self.assertEqual(hc_trace(rows, [8, 11, 16, 5])["packed"], 194)
        for widths in ([11], [16, 11], [8, 7], [16, 16]):
            with self.assertRaises(ValueError):
                hc_trace(rows, widths)
        for change in (dict(Grid_Size_X=320*32), dict(Dispatch_Id=3), dict(Kernel_Name="fallback")):
            with self.assertRaises(ValueError):
                hc_trace([dict(rows[0], **change), *rows[1:]], [11, 16])
