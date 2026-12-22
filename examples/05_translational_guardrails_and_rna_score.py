#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Example 05: Translational safeguards & 32-gene 4-module transcriptomic scoring."""

from pathlib import Path
import numpy as np
import pandas as pd

from persisterscope import (
    BloodFirstGreyZoneCalibrator,
    audit_dose_windows,
    conditional_plasticity_lower_bound,
    mccormick_combination_tolerance,
    score_frozen_persisterscope,
)


def main() -> None:
    # 1. Pre-assay McCormick combination tolerance
    combo = mccormick_combination_tolerance(
        mal_bounds_drug1=(0.35, 0.52),
        mal_bounds_drug2=(0.40, 0.68),
        healthy_bounds_drug1=(0.90, 0.98),
        healthy_bounds_drug2=(0.91, 0.97),
        tau_malignant=0.60,
        tau_healthy=0.80,
    )
    print(
        f"[Combination Envelope] Bliss mal_upper={combo.malignant_upper_bliss:.3f}, "
        f"healthy_lower={combo.healthy_lower_bliss:.3f}, exp(Gamma*)={combo.critical_antagonism_multiplier:.2f}x"
    )

    # 2. Multi-dose window audit + 10% FBS vs unbound human plasma exposure check
    pk_audit = audit_dose_windows(
        drug_id="Venetoclax",
        concentrations=[0.01, 0.05, 0.25, 1.0, 5.0],
        malignant_mean=[0.88, 0.60, 0.36, 0.24, 0.18],
        malignant_se=[0.03, 0.03, 0.03, 0.02, 0.02],
        healthy_mean=[0.96, 0.93, 0.90, 0.85, 0.70],
        healthy_se=[0.02, 0.02, 0.02, 0.02, 0.03],
        cmax_plasma=3.40,
        fu_plasma=0.01,
        serum_fraction=0.10,
    )
    print(
        f"[Unbound PK Filter]    c*={pk_audit.optimal_submaximal_dose} uM, "
        f"f_u,media={pk_audit.fu_media:.4f}, "
        f"total_Cmax_ok={pk_audit.passes_total_cmax}, unbound_Cmax_ok={pk_audit.passes_unbound_cmax}"
    )

    # 3. Two-stage peripheral-blood grey-zone calibration
    rng = np.random.default_rng(7)
    bm_scores = rng.uniform(-0.15, 0.40, size=200)
    pb_scores = bm_scores + rng.normal(0.0, 0.06, size=200)
    triage = BloodFirstGreyZoneCalibrator(threshold_center=0.10, target_agreement=0.95).fit(pb_scores, bm_scores)
    print(
        f"[Blood-First Triage]   direct_PB={100*triage.direct_blood_fraction:.1f}%, "
        f"two_stage_concordance={100*triage.two_stage_concordance:.1f}%"
    )

    # 4. Longitudinal state-transition 95% lower bound L_95(s; g_max)
    plas = conditional_plasticity_lower_bound(
        counts_baseline=[640, 290, 65, 5],
        counts_treated=[100, 175, 245, 380],
        survival_floor=0.22,
        max_expansion=1.0,
    )
    print(f"[Plasticity Bound]     L_95(s=0.22, g_max=1) = {100*plas.lower_bound_95:.2f}%")

    # 5. Canonical 32-gene 4-module transcriptomic scoring
    rna_df = pd.read_csv(Path(__file__).parent / "data" / "bulk_rna_32gene_demo.csv", index_col=0)
    expr_map = {str(gene): rna_df.loc[gene].to_numpy(dtype=np.float64) for gene in rna_df.index}
    scored = score_frozen_persisterscope(expr_map, n_samples=rna_df.shape[1], mode="MIL_Plus_KL")
    print("[32-Gene Persistence Scores]")
    for sample_id, val in zip(rna_df.columns, scored["standardized_scores"]):
        print(f"  {sample_id:<20s}  z_score = {val:+.3f}")


if __name__ == "__main__":
    main()
