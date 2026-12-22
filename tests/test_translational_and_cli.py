# -*- coding: utf-8 -*-
"""Unit tests for translational safeguards, 32-gene scoring and CLI subcommands."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
import numpy as np

from persisterscope import (
    BloodFirstGreyZoneCalibrator,
    TranscriptomicDistiller,
    audit_dose_windows,
    canonical_panel_manifest_sha256,
    compute_4module_pathway_scores,
    conditional_plasticity_lower_bound,
    deconfound_two_compartment_retention,
    mccormick_combination_tolerance,
    score_frozen_persisterscope,
    unbound_media_fraction,
)
from persisterscope.cli import main as cli_main


class TestTranslationalAndCLI(unittest.TestCase):
    def test_translational_guardrails(self) -> None:
        # 10% FBS free-drug amplification for 99% plasma-bound inhibitor (~9.17x)
        fu_med = unbound_media_fraction(0.01, serum_fraction=0.10)
        self.assertLess(abs(fu_med / 0.01 - 9.1743), 1e-3)

        win = audit_dose_windows(
            drug_id="CompoundA",
            concentrations=[0.05, 0.25, 1.0, 4.0],
            malignant_mean=[0.75, 0.38, 0.25, 0.18],
            malignant_se=[0.02, 0.02, 0.02, 0.02],
            healthy_mean=[0.95, 0.91, 0.86, 0.65],
            healthy_se=[0.01, 0.01, 0.01, 0.02],
            cmax_plasma=2.0,
            fu_plasma=0.01,
        )
        self.assertEqual(win.optimal_submaximal_dose, 0.25)
        self.assertEqual(win.lowest_selective_dose, 0.25)
        self.assertIs(win.passes_total_cmax, True)
        self.assertIs(win.passes_unbound_cmax, False)  # 0.25 * 0.0917 > 0.01 * 2.0

        combo = mccormick_combination_tolerance((0.4, 0.5), (0.5, 0.8), (0.92, 0.98), (0.92, 0.98))
        self.assertTrue(combo.guaranteed_under_bliss_independence)
        self.assertTrue(combo.guaranteed_pre_assay)
        self.assertGreater(combo.critical_antagonism_multiplier, 1.0)

        # Pure clonal selection without state transition yields L_95 == 0
        pure_sel = conditional_plasticity_lower_bound([800, 200], [600, 400], survival_floor=0.50, max_expansion=1.0)
        self.assertEqual(pure_sel.lower_bound, 0.0)
        self.assertEqual(pure_sel.lower_bound_95, 0.0)

        # Strong state transition yields strictly positive L_95
        trans = conditional_plasticity_lower_bound([980, 20], [200, 800], survival_floor=0.35, max_expansion=1.0)
        self.assertGreater(trans.lower_bound, 0.50)

        rng = np.random.default_rng(11)
        bm = rng.uniform(-0.1, 0.35, size=150)
        pb = bm + rng.normal(0.0, 0.04, size=150)
        tri = BloodFirstGreyZoneCalibrator(threshold_center=0.10, target_agreement=0.95).fit(pb, bm)
        self.assertGreaterEqual(tri.two_stage_concordance, 0.95)

    def test_canonical_32gene_panel_aliases_and_distillation(self) -> None:
        self.assertEqual(len(canonical_panel_manifest_sha256()), 64)
        rng = np.random.default_rng(5)
        # Use HGNC aliases COXFA4 -> NDUFA4 and PUMA -> BBC3
        genes = [
            "CD36", "LYZ", "S100A8", "S100A9", "CD14", "VCAN", "FCN1", "ITGAM", "MAFB", "CEBPB", "CCR2", "CSF1R",
            "MCL1", "BCL2A1", "BCL-XL", "BIRC3", "XIAP", "NOXA", "PUMA",
            "COXFA4", "NDUFB2", "COX4I1", "COX5B", "COX6C", "UQCRB", "ATP5F1A", "ATP5MC2", "VDAC1", "SOD2", "CPT1A", "PDK4",
            "BCL2",
        ]
        expr = {g: rng.standard_normal(12) for g in genes}
        X_mod, counts = compute_4module_pathway_scores(expr, n_samples=12)
        self.assertEqual(X_mod.shape, (12, 4))
        self.assertEqual(sum(counts.values()), 32)

        scored = score_frozen_persisterscope(expr, n_samples=12, mode="MIL_Plus_KL")
        self.assertEqual(scored["scores"].shape, (12,))

        r_mal = deconfound_two_compartment_retention(
            m_total_obs=np.linspace(0.35, 0.85, 12),
            m_gated_obs=np.linspace(0.20, 0.60, 12),
            pi_malignant=np.full(12, 0.70),
        )
        distiller = TranscriptomicDistiller(ridge_alpha=1.0).fit(X_mod, r_mal)
        self.assertEqual(distiller.predict(X_mod).shape, (12,))

    def test_cli_end_to_end_subcommands(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        demo_dir = repo_root / "examples" / "data"

        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            tmp_path = Path(td)
            fit_out = tmp_path / "fit_counts.json"
            self.assertEqual(
                cli_main([
                    "fit-counts",
                    "--input", str(demo_dir / "plate_counts_demo.csv"),
                    "--latent-dim", "6",
                    "--output", str(fit_out),
                ]),
                0,
            )
            self.assertTrue(fit_out.exists())

            self.assertEqual(
                cli_main([
                    "retract-kl",
                    "--r-base", "0.45,0.55,0.90",
                    "--delta", "-0.5,0.5,0.0",
                    "--pi", "0.4,0.3,0.3",
                    "--b-gate", "0.92,0.88,0.04",
                ]),
                0,
            )

            cert_out = tmp_path / "cert.json"
            self.assertEqual(
                cli_main([
                    "certify",
                    "--input", str(demo_dir / "mixture_pools_demo.json"),
                    "--assumption-set", "C_MS",
                    "--output", str(cert_out),
                ]),
                0,
            )
            self.assertTrue(cert_out.exists())

            plan_out = tmp_path / "plan.json"
            self.assertEqual(
                cli_main([
                    "plan-pools",
                    "--input", str(demo_dir / "mixture_pools_demo.json"),
                    "--policy", "P2",
                    "--budget", "4",
                    "--output", str(plan_out),
                ]),
                0,
            )
            self.assertTrue(plan_out.exists())

            wells_out = tmp_path / "wells.json"
            self.assertEqual(
                cli_main([
                    "select-wells",
                    "--input", str(demo_dir / "biopsy_candidates_demo.csv"),
                    "--budget", "4",
                    "--output", str(wells_out),
                ]),
                0,
            )
            self.assertTrue(wells_out.exists())

            rna_out = tmp_path / "rna_scores.csv"
            self.assertEqual(
                cli_main([
                    "score-rna",
                    "--input", str(demo_dir / "bulk_rna_32gene_demo.csv"),
                    "--output", str(rna_out),
                ]),
                0,
            )
            self.assertTrue(rna_out.exists())

            self.assertEqual(
                cli_main([
                    "audit-pk",
                    "--drug", "Venetoclax",
                    "--doses", "0.01,0.05,0.25,1.0,5.0",
                    "--mal-mean", "0.88,0.60,0.36,0.24,0.18",
                    "--mal-se", "0.03,0.03,0.03,0.02,0.02",
                    "--healthy-mean", "0.96,0.93,0.90,0.85,0.70",
                    "--healthy-se", "0.02,0.02,0.02,0.02,0.03",
                    "--cmax-plasma", "3.40",
                    "--fu-plasma", "0.01",
                ]),
                0,
            )

            self.assertEqual(
                cli_main([
                    "plasticity-bound",
                    "--baseline-counts", "640,290,65,5",
                    "--treated-counts", "100,175,245,380",
                    "--survival-floor", "0.22",
                ]),
                0,
            )


if __name__ == "__main__":
    unittest.main()
