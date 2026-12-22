# -*- coding: utf-8 -*-
"""Translational clinical guardrails for ex vivo functional drug screens.

Implements four quantitative safeguards:
  1. Independent rectangular bilinear monotherapy bounds & critical antagonism tolerance.
  2. Multi-concentration simultaneous Sidak/Bonferroni window auditing coupled with
     first-order mass-action serum-dilution unbound plasma exposure filtering.
  3. Two-stage peripheral-blood grey-zone calibration with marrow reflex (including
     leave-one-donor-out evaluation).
  4. Survival- and proliferation-coupled Clopper-Pearson lower bound L_{1-alpha}(s; g_max)
     on excess cellular state transitions in destructive longitudinal single-cell snapshots.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import beta as beta_dist, norm

from persisterscope.types import (
    CombinationEnvelopeResult,
    DoseWindowAuditResult,
    PlasticityBoundResult,
    TriageCalibrationResult,
)


def mccormick_combination_tolerance(
    mal_bounds_drug1: Tuple[float, float],
    mal_bounds_drug2: Tuple[float, float],
    healthy_bounds_drug1: Tuple[float, float],
    healthy_bounds_drug2: Tuple[float, float],
    tau_malignant: float = 0.60,
    tau_healthy: float = 0.80,
    cap_retention: float = 1.5,
) -> CombinationEnvelopeResult:
    """Computes independent rectangular Bliss product bounds and critical antagonism tolerance exp(Gamma*).

    Assumes non-negative monotherapy retention intervals `[l_1, u_1]` and `[l_2, u_2]` without
    cross-drug coupling constraints, under bounded multiplicative interaction departures
    `exp(-Gamma) r_1 r_2 <= r_12 <= exp(+Gamma) r_1 r_2` (`Gamma >= 0`), capped at `cap_retention`.
    `guaranteed_under_bliss_independence` indicates whether the worst-case product satisfies
    `(tau_malignant, tau_healthy)` at `Gamma = 0` (zero antagonism).
    """
    u_mal_1 = max(0.0, float(mal_bounds_drug1[1]))
    u_mal_2 = max(0.0, float(mal_bounds_drug2[1]))
    l_norm_1 = max(0.0, float(healthy_bounds_drug1[0]))
    l_norm_2 = max(0.0, float(healthy_bounds_drug2[0]))

    cap = float(cap_retention)
    u_mal_bliss = min(cap, u_mal_1 * u_mal_2)
    h_norm_bliss = min(cap, l_norm_1 * l_norm_2)

    ratio_mal = float(tau_malignant) / max(u_mal_bliss, 1e-12)
    ratio_norm = h_norm_bliss / max(float(tau_healthy), 1e-12)
    crit_mult = float(min(ratio_mal, ratio_norm))
    return CombinationEnvelopeResult(
        malignant_upper_bliss=u_mal_bliss,
        healthy_lower_bliss=h_norm_bliss,
        critical_antagonism_multiplier=crit_mult,
        guaranteed_under_bliss_independence=bool(crit_mult >= 1.0),
    )


def unbound_media_fraction(fu_plasma: float, serum_fraction: float = 0.10) -> float:
    """First-order linear protein-dilution estimate of free-drug fraction in culture media.

    f_{u,media} = 1 / (1 + nu * (f_{u,plasma}^{-1} - 1)), where nu is serum volume fraction
    (e.g. nu = 0.10 for 10% FBS), assuming non-saturating binding and comparable binding
    capacity per unit serum volume.
    """
    fu = float(fu_plasma)
    nu = float(serum_fraction)
    if not (0.0 < fu <= 1.0):
        raise ValueError(f"fu_plasma must lie in (0, 1], got {fu}")
    if not (0.0 <= nu <= 1.0):
        raise ValueError(f"serum_fraction must lie in [0, 1], got {nu}")
    return float(1.0 / (1.0 + nu * (1.0 / fu - 1.0)))


def audit_dose_windows(
    drug_id: str,
    concentrations: Sequence[float],
    malignant_mean: Sequence[float],
    malignant_se: Sequence[float],
    healthy_mean: Sequence[float],
    healthy_se: Sequence[float],
    tau_malignant: float = 0.60,
    tau_healthy: float = 0.80,
    alpha: float = 0.05,
    multiplicity: str = "bonferroni",
    cmax_plasma: Optional[float] = None,
    fu_plasma: Optional[float] = None,
    serum_fraction: float = 0.10,
) -> DoseWindowAuditResult:
    """Audits a multi-concentration series for selective windows and estimated unbound PK reachability.

    Separates strictly sub-maximal selective concentrations (`optimal_submaximal_dose < c_max`,
    `None` when only `c_max` qualifies) from `lowest_selective_dose` across all tested concentrations.
    """
    c_arr = np.asarray(concentrations, dtype=np.float64)
    order = np.argsort(c_arr)
    c_arr = c_arr[order]
    m_mu = np.asarray(malignant_mean, dtype=np.float64)[order]
    m_se = np.asarray(malignant_se, dtype=np.float64)[order]
    h_mu = np.asarray(healthy_mean, dtype=np.float64)[order]
    h_se = np.asarray(healthy_se, dtype=np.float64)[order]

    G = c_arr.size
    if G == 0:
        raise ValueError("concentrations must be non-empty.")

    if multiplicity == "bonferroni":
        z_crit = float(norm.ppf(1.0 - float(alpha) / (4.0 * G)))
    elif multiplicity == "sidak":
        p_each = 1.0 - (1.0 - float(alpha)) ** (1.0 / (2.0 * G))
        z_crit = float(norm.ppf(1.0 - 0.5 * p_each))
    elif multiplicity == "pointwise":
        z_crit = float(norm.ppf(1.0 - 0.5 * float(alpha)))
    else:
        raise ValueError("multiplicity must be 'bonferroni', 'sidak' or 'pointwise'.")

    mal_upper = m_mu + z_crit * m_se
    hlth_lower = h_mu - z_crit * h_se
    in_win = (mal_upper <= float(tau_malignant)) & (hlth_lower >= float(tau_healthy))
    sel_concs = tuple(float(c) for c in c_arr[in_win])
    lowest_sel: Optional[float] = float(sel_concs[0]) if sel_concs else None

    cmax_tested = float(c_arr[-1])
    sub_mask = in_win & (c_arr < cmax_tested - 1e-12)
    c_star_submax: Optional[float] = None
    gain_vs_cmax: Optional[float] = None
    if np.any(sub_mask):
        sub_indices = np.flatnonzero(sub_mask)
        best_sub = int(sub_indices[np.argmax(hlth_lower[sub_indices])])
        c_star_submax = float(c_arr[best_sub])
        gain_vs_cmax = float(h_mu[best_sub] - h_mu[-1])

    dose_for_pk = c_star_submax if c_star_submax is not None else lowest_sel
    passes_tot: Optional[bool] = None
    passes_unb: Optional[bool] = None
    fu_med: Optional[float] = None
    if dose_for_pk is not None and cmax_plasma is not None:
        passes_tot = bool(dose_for_pk <= float(cmax_plasma))
        if fu_plasma is not None:
            fu_med = unbound_media_fraction(float(fu_plasma), serum_fraction=serum_fraction)
            passes_unb = bool(dose_for_pk * fu_med <= float(fu_plasma) * float(cmax_plasma))

    return DoseWindowAuditResult(
        drug_id=str(drug_id),
        selective_concentrations=sel_concs,
        optimal_submaximal_dose=c_star_submax,
        lowest_selective_dose=lowest_sel,
        healthy_retention_gain_vs_cmax=gain_vs_cmax,
        passes_total_cmax=passes_tot,
        passes_unbound_cmax=passes_unb,
        fu_media=fu_med,
    )


class BloodFirstGreyZoneCalibrator:
    """Calibrates a protective grey zone around a peripheral-blood score threshold for marrow reflex triage."""

    def __init__(self, threshold_center: float = 0.10, target_agreement: float = 0.952) -> None:
        self.threshold_center = float(threshold_center)
        self.target_agreement = float(target_agreement)
        self.delta_: Optional[float] = None

    def fit(self, blood_scores: np.ndarray, marrow_scores: np.ndarray) -> TriageCalibrationResult:
        """Calibrates grey-zone half-width `delta_` on training pairs and returns in-sample summary."""
        pb = np.asarray(blood_scores, dtype=np.float64).reshape(-1)
        bm = np.asarray(marrow_scores, dtype=np.float64).reshape(-1)
        if pb.size != bm.size or pb.size == 0:
            raise ValueError("blood_scores and marrow_scores must have matching non-zero length.")

        c0 = self.threshold_center
        bm_pos = bm >= c0
        pb_pos = pb >= c0

        grid = np.linspace(0.0, float(np.max(np.abs(pb - c0))) + 1e-6, 400)
        chosen_delta = float(grid[-1])
        for d in grid:
            direct = np.abs(pb - c0) > d
            n_dir = int(np.sum(direct))
            n_correct_dir = int(np.sum(pb_pos[direct] == bm_pos[direct]))
            n_reflex = int(pb.size - n_dir)
            two_stage_acc = (n_correct_dir + n_reflex) / float(pb.size)
            if two_stage_acc >= self.target_agreement:
                chosen_delta = float(d)
                break

        self.delta_ = chosen_delta
        return self.evaluate(pb, bm, evaluation_mode="in_sample")

    def evaluate(
        self,
        blood_scores: np.ndarray,
        marrow_scores: np.ndarray,
        evaluation_mode: str = "out_of_sample",
    ) -> TriageCalibrationResult:
        """Evaluates a fitted grey-zone margin; returns `direct_blood_concordance=None` when 0 calls are direct."""
        if self.delta_ is None:
            raise RuntimeError("Call fit() before evaluate().")
        pb = np.asarray(blood_scores, dtype=np.float64).reshape(-1)
        bm = np.asarray(marrow_scores, dtype=np.float64).reshape(-1)
        if pb.size != bm.size or pb.size == 0:
            raise ValueError("blood_scores and marrow_scores must have matching non-zero length.")

        c0 = self.threshold_center
        direct = np.abs(pb - c0) > self.delta_
        n_dir = int(np.sum(direct))
        n_ref = int(pb.size - n_dir)
        n_corr_dir = int(np.sum((pb[direct] >= c0) == (bm[direct] >= c0)))
        dir_frac = n_dir / float(pb.size)
        ref_frac = n_ref / float(pb.size)
        dir_conc: Optional[float] = (n_corr_dir / float(n_dir)) if n_dir > 0 else None
        two_stage = (n_corr_dir + n_ref) / float(pb.size)
        return TriageCalibrationResult(
            threshold_center=c0,
            grey_zone_half_width=float(self.delta_),
            direct_blood_fraction=dir_frac,
            referral_fraction=ref_frac,
            direct_blood_concordance=dir_conc,
            two_stage_concordance=two_stage,
            n_direct=n_dir,
            n_referred=n_ref,
            evaluation_mode=evaluation_mode,
        )

    def evaluate_leave_one_donor_out(
        self,
        blood_scores: np.ndarray,
        marrow_scores: np.ndarray,
        donor_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, object]:
        """Refits the grey-zone margin in each leave-one-donor-out fold and evaluates held-out decisions."""
        pb = np.asarray(blood_scores, dtype=np.float64).reshape(-1)
        bm = np.asarray(marrow_scores, dtype=np.float64).reshape(-1)
        if donor_ids is None:
            donors = np.asarray([f"donor_{i}" for i in range(pb.size)])
        else:
            donors = np.asarray([str(d) for d in donor_ids])
        if not (pb.size == bm.size == donors.size) or pb.size == 0:
            raise ValueError("blood_scores, marrow_scores and donor_ids must have identical non-zero length.")
        uniq_donors = list(dict.fromkeys(donors.tolist()))
        if len(uniq_donors) < 2:
            raise ValueError("Leave-one-donor-out evaluation requires at least 2 distinct donors.")

        c0 = self.threshold_center
        total_dir = 0
        total_ref = 0
        total_corr_dir = 0
        donor_two_stage: List[float] = []
        fold_deltas: Dict[str, float] = {}

        for d_id in uniq_donors:
            te = donors == d_id
            tr = ~te
            cal = BloodFirstGreyZoneCalibrator(self.threshold_center, self.target_agreement)
            cal.fit(pb[tr], bm[tr])
            fold_res = cal.evaluate(pb[te], bm[te], evaluation_mode="leave_one_donor_out")
            fold_deltas[d_id] = fold_res.grey_zone_half_width
            total_dir += fold_res.n_direct
            total_ref += fold_res.n_referred
            if fold_res.n_direct > 0 and fold_res.direct_blood_concordance is not None:
                total_corr_dir += int(round(fold_res.direct_blood_concordance * fold_res.n_direct))
            donor_two_stage.append(fold_res.two_stage_concordance)

        n_tot = int(pb.size)
        return {
            "evaluation_mode": "leave_one_donor_out",
            "n_decisions": n_tot,
            "n_donors": len(uniq_donors),
            "n_direct": total_dir,
            "n_referred": total_ref,
            "direct_blood_fraction": total_dir / float(n_tot),
            "referral_fraction": total_ref / float(n_tot),
            "direct_blood_concordance": (total_corr_dir / float(total_dir)) if total_dir > 0 else None,
            "pooled_two_stage_concordance": (total_corr_dir + total_ref) / float(n_tot),
            "donor_weighted_two_stage_concordance": float(np.mean(donor_two_stage)),
            "fold_grey_zone_half_widths": fold_deltas,
        }


def _clopper_pearson_upper(k: int, n: int, alpha_one_sided: float) -> float:
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - alpha_one_sided, k + 1, n - k))


def _clopper_pearson_lower(k: int, n: int, alpha_one_sided: float) -> float:
    if k <= 0:
        return 0.0
    return float(beta_dist.ppf(alpha_one_sided, k, n - k + 1))


def conditional_plasticity_lower_bound(
    counts_baseline: Sequence[int],
    counts_treated: Sequence[int],
    survival_floor: float,
    max_expansion: float = 1.0,
    alpha: float = 0.05,
    survival_is_range_lower_end: bool = False,
) -> PlasticityBoundResult:
    """Computes conditional `(1 - alpha)` lower bound on excess state transitions from population snapshots.

    L_{1-alpha}(s; g_max) = sum_{k=1}^K max(0, L_{t,k} - g_max * U_{0,k} / s_underline),
    allocating one-sided Clopper-Pearson tail error `alpha / (2 K)` for a fixed survival floor
    or `alpha / (3 K)` when using the lower endpoint of a survival bracket. Note that this bounds
    net compositional excess beyond selective survival and division under independent multinomial
    sampling; it does not replace direct single-cell lineage barcoding when state transitions are
    balanced in opposite directions.
    """
    n0_vec = np.asarray(counts_baseline, dtype=np.int64).reshape(-1)
    nt_vec = np.asarray(counts_treated, dtype=np.int64).reshape(-1)
    if n0_vec.size != nt_vec.size or n0_vec.size == 0:
        raise ValueError("counts_baseline and counts_treated must have identical non-zero length K.")
    if np.any(n0_vec < 0) or np.any(nt_vec < 0):
        raise ValueError("Cell counts must be non-negative.")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}")

    N0 = int(np.sum(n0_vec))
    Nt = int(np.sum(nt_vec))
    if N0 <= 0 or Nt <= 0:
        raise ValueError("Total baseline and treated cell counts must be positive.")
    s_floor = float(survival_floor)
    g_max = float(max_expansion)
    if s_floor <= 0.0 or g_max <= 0.0:
        raise ValueError("survival_floor and max_expansion must be strictly positive.")

    K = n0_vec.size
    alpha_tail = float(alpha) / (3.0 * K if survival_is_range_lower_end else 2.0 * K)

    p0_hat = n0_vec / float(N0)
    pt_hat = nt_vec / float(Nt)
    point_excess = float(np.sum(np.maximum(0.0, pt_hat - (g_max / s_floor) * p0_hat)))

    excess_vec = np.zeros(K, dtype=np.float64)
    for k in range(K):
        u0_k = _clopper_pearson_upper(int(n0_vec[k]), N0, alpha_tail)
        lt_k = _clopper_pearson_lower(int(nt_vec[k]), Nt, alpha_tail)
        excess_vec[k] = max(0.0, lt_k - (g_max * u0_k) / s_floor)

    return PlasticityBoundResult(
        lower_bound=float(np.sum(excess_vec)),
        point_excess=point_excess,
        per_state_excess=excess_vec,
        survival_floor=s_floor,
        max_expansion=g_max,
        confidence_level=1.0 - float(alpha),
    )
