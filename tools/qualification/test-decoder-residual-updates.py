# SPDX-License-Identifier: MIT
import unittest

from decoder_residual_updates import decompose, unexplained_by_scalar_mixing


class ResidualUpdateTests(unittest.TestCase):
    def test_separate_branches_and_incoming_state(self):
        # Stream s receives two scalar-weighted vectors. Engines have
        # different input residuals, which must cancel in their increments.
        prev = [[5] * 16, [-9] * 16]
        att = [[1, 0, 0, 0], [0, 1, 0, 0]]
        left = [v for s in range(1, 5) for v in (s, 0, 2*s, 0)]
        right = [v for s in range(1, 5) for v in (0, s, 0, 2*s)]
        curr = [[a+b for a, b in zip(p, d)] for p, d in zip(prev, [left, right])]
        terminal = [a-b for a, b in zip(left, right)]
        row = decompose(prev, curr, att, terminal, 4)
        self.assertEqual(row['attention_span_dimension'], 2)
        self.assertAlmostEqual(row['orthogonal_squared_fraction'], 0.8)
        self.assertAlmostEqual(row['signed_projection_onto_final_error'], 1.0)
        for defect in row['single_engine_rank_one_relative_residual']:
            self.assertAlmostEqual(defect, 0.0)
        # Rotating every feature vector preserves both branches and distances.
        def rotate(flat):
            return [flat[i+(j+1)%4] for i in range(0,len(flat),4) for j in range(4)]
        rotated = decompose(list(map(rotate, prev)), list(map(rotate, curr)),
                            list(map(rotate, att)), rotate(terminal), 4)
        self.assertAlmostEqual(rotated['orthogonal_update_rms'], row['orthogonal_update_rms'])

    def test_collinear_attention_and_zero_difference(self):
        prev = [[0]*4, [0]*4]
        curr = [[2, 0, 3, 0], [1, 0, 2, 0]]
        att = [[1, 0], [-7, 0]]
        row = decompose(prev, curr, att, [1, 0, 1, 0], 2)
        self.assertEqual(row['attention_span_dimension'], 1)
        self.assertEqual(row['orthogonal_squared_fraction'], 0.0)
        same = decompose(prev, prev, att, prev[0], 2)
        self.assertEqual(same['orthogonal_update_rms'], 0)
        self.assertIsNone(same['orthogonal_squared_fraction'])
        self.assertIsNone(same['signed_projection_onto_final_error'])

    def test_scalar_mixing_and_new_output_direction(self):
        before = [[2] * 8, [-4] * 8]
        attention = [[1,0,0,0], [0,1,0,0]]
        ref = [0,0,1,0, 0,0,3,0]
        native = [2,0,3,0, 0,2,-4,0]
        after = [[x+y for x,y in zip(p,d)] for p,d in zip(before,(native,ref))]
        self.assertAlmostEqual(unexplained_by_scalar_mixing(before, after, attention, 4), 0)
        # Only a fourth, independent direction survives the three-vector fit.
        after[0][3] += 3
        self.assertAlmostEqual(unexplained_by_scalar_mixing(before, after, attention, 4), 9/70)
        self.assertIsNone(unexplained_by_scalar_mixing(before, before, attention, 4))
        with self.assertRaises(ValueError):
            unexplained_by_scalar_mixing(before, after, attention, 3)

    def test_close_but_distinct_attention_directions(self):
        zero = [[0]*3, [0]*3]
        att = [[1, 0, 0], [1, 1e-7, 0]]
        row = decompose(zero, [[0, 0, 1], zero[1]], att, [0, 0, 1], 3)
        self.assertEqual(row['attention_span_dimension'], 2)
        self.assertAlmostEqual(row['orthogonal_squared_fraction'], 1)

    def test_partial_stream_is_rejected(self):
        with self.assertRaises(ValueError):
            decompose([[0]*3]*2, [[0]*3]*2, [[1, 0]]*2, [0]*3, 2)


if __name__ == '__main__':
    unittest.main()
