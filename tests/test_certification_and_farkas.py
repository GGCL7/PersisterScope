# -*- coding: utf-8 -*-
"""Unit tests for polyhedral LP certification, Theorem 1 geometry and Farkas conflict witnesses."""

import unittest
import numpy as np

from persisterscope import (
    AssumptionSet,
    EpistemicState,
    LinearQuery,
    MixturePoolObservation,
    PolyhedralCertifier,
    audit_retained_mass_widths,
)


class TestCertificationAndFarkas(unittest.TestCase):
    def test_bystander_vs_target_aligned_channel_identifiability(self) -> None:
        # Fig. 3b analytic example: 4 equal states, 0.96 <= r_A + r_B <= 1.04, 1.96 <= sum(r) <= 2.04
        A_base = np.array(
            [
                [0.25, 0.25, 0.25, 0.25],
                [0.25, 0.25, 0.00, 0.00],
            ],
            dtype=np.float64,
        )
        pool_base = MixturePoolObservation("base", A_base, np.array([0.50, 0.25]), np.array([0.01, 0.01]))
        query = LinearQuery("rA_minus_rB", np.array([1.0, -1.0, 0.0, 0.0]))
        cert = PolyhedralCertifier(num_states=4, r_max=1.5)

        c_base = cert.certify_query([pool_base], query, AssumptionSet.C_M)
        self.assertEqual(c_base.state, EpistemicState.UNCERTIFIED_ABSTAINED)
        assert c_base.lower_bound is not None and c_base.upper_bound is not None
        self.assertLess(abs(c_base.lower_bound - (-1.04)), 1e-5)
        self.assertLess(abs(c_base.upper_bound - 1.04), 1e-5)

        # Adding bystander C channel (0.56 <= r_C <= 0.64) raises rank 2 -> 3 without narrowing r_A - r_B
        A_bys = np.vstack([A_base, [0.0, 0.0, 0.25, 0.0]])
        pool_bys = MixturePoolObservation("add_C", A_bys, np.array([0.50, 0.25, 0.15]), np.array([0.01, 0.01, 0.01]))
        c_bys = cert.certify_query([pool_bys], query, AssumptionSet.C_M)
        self.assertEqual(c_bys.state, EpistemicState.UNCERTIFIED_ABSTAINED)
        assert c_bys.lower_bound is not None and c_bys.upper_bound is not None
        self.assertLess(abs(c_bys.lower_bound - (-1.04)), 1e-5)
        self.assertLess(abs(c_bys.upper_bound - 1.04), 1e-5)

        # Adding target-aligned channel measuring A (r_A = 0.80 +/- 0.04) certifies [0.48, 0.72]
        A_tgt = np.vstack([A_base, [0.25, 0.0, 0.0, 0.0]])
        pool_tgt = MixturePoolObservation("add_A", A_tgt, np.array([0.50, 0.25, 0.20]), np.array([0.01, 0.01, 0.01]))
        c_tgt = cert.certify_query([pool_tgt], query, AssumptionSet.C_M)
        self.assertEqual(c_tgt.state, EpistemicState.CERTIFIED_POSITIVE)
        self.assertEqual(c_tgt.certified_sign, 1)
        assert c_tgt.lower_bound is not None and c_tgt.upper_bound is not None
        self.assertLess(abs(c_tgt.lower_bound - 0.48), 1e-5)
        self.assertLess(abs(c_tgt.upper_bound - 0.72), 1e-5)

    def test_multipool_sharing_h_crit_and_farkas_conflict(self) -> None:
        r_true = np.array([0.20, 0.80, 0.75, 0.55], dtype=np.float64)
        b = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
        pis = [
            np.array([0.25, 0.25, 0.25, 0.25]),
            np.array([0.70, 0.10, 0.10, 0.10]),
            np.array([0.10, 0.70, 0.10, 0.10]),
        ]
        pools = [
            MixturePoolObservation(f"p{i}", np.vstack([p, p * b]), np.vstack([p, p * b]) @ r_true, np.array([0.02, 0.02]))
            for i, p in enumerate(pis)
        ]
        query = LinearQuery("r0_minus_r1", np.array([1.0, -1.0, 0.0, 0.0]))
        cert = PolyhedralCertifier(num_states=4, r_max=1.5)

        res = cert.certify_query(pools, query, AssumptionSet.C_MS, sharing_eps=0.05)
        self.assertEqual(res.state, EpistemicState.CERTIFIED_NEGATIVE)
        self.assertEqual(res.certified_sign, -1)
        assert res.lower_bound is not None and res.upper_bound is not None
        self.assertTrue(res.lower_bound <= -0.60 <= res.upper_bound)
        self.assertIsNotNone(res.critical_flip_radius)
        assert res.critical_flip_radius is not None
        self.assertGreater(res.critical_flip_radius, 0.05)

        # Inject incompatible non-additive jump in pool 1
        bad_pool = MixturePoolObservation("bad", pools[1].operator, pools[1].y_obs + 0.35, np.array([0.02, 0.02]))
        conf = cert.certify_query([pools[0], pools[1], bad_pool], query, AssumptionSet.C_MS, sharing_eps=0.01)
        self.assertEqual(conf.state, EpistemicState.INCOMPATIBLE_CONFLICT)
        self.assertIsNone(conf.lower_bound)
        self.assertIsNone(conf.upper_bound)
        self.assertIsNotNone(conf.farkas_witness)
        assert conf.farkas_witness is not None
        self.assertTrue(conf.farkas_witness.is_infeasible)
        self.assertGreater(conf.farkas_witness.dual_contradiction_margin, 0.0)
        self.assertIsNotNone(conf.farkas_witness.min_inflation_alpha)
        assert conf.farkas_witness.min_inflation_alpha is not None
        self.assertGreater(conf.farkas_witness.min_inflation_alpha, 1.0)

    def test_retained_malignant_mass_width_ordering(self) -> None:
        pi = np.array([0.38, 0.37, 0.25], dtype=np.float64)
        b = np.array([0.94, 0.86, 0.04], dtype=np.float64)
        r_true = np.array([0.35, 0.55, 0.90], dtype=np.float64)
        A_p = np.vstack([pi, pi * b])
        audit = audit_retained_mass_widths(pi, b, A_p @ r_true, np.array([0.02, 0.02]))
        self.assertEqual(audit["feasible"], 1.0)
        self.assertLess(audit["total_malignant_width"], audit["substate_diff_width"])
        self.assertGreater(audit["ratio"], 1.0)


if __name__ == "__main__":
    unittest.main()
