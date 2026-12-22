# -*- coding: utf-8 -*-
"""Resolution-aware transcriptomic distillation and canonical 32-gene persistence scoring.

Provides:
  - Canonical 32-gene four-module specification (with HGNC alias resolution) shared across
    adult and paediatric AML cohorts.
  - Cohort and frozen-reference per-gene z-score standardization with explicit module
    completeness auditing.
  - Count-deconfounded bulk RNA ridge distillation (`TranscriptomicDistiller`) removing
    non-malignant bystander dilution via two-compartment subtraction or MIL + KL retraction
    without silent label fallback on infeasible specimens.
"""

from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np

from persisterscope.retraction import retract_onto_observed_moments


CANONICAL_4PATHWAY_GENES: Dict[str, Tuple[str, ...]] = {
    "Monocytic_CD36_Persister": (
        "CD36", "LYZ", "S100A8", "S100A9", "CD14", "VCAN",
        "FCN1", "ITGAM", "MAFB", "CEBPB", "CCR2", "CSF1R",
    ),
    "Escape_MCL1_BCL2A1": (
        "MCL1", "BCL2A1", "BCL2L1", "BIRC3", "XIAP", "PMAIP1", "BBC3",
    ),
    "OXPHOS_Mitochondrial": (
        "NDUFA4", "NDUFB2", "COX4I1", "COX5B", "COX6C", "UQCRB",
        "ATP5F1A", "ATP5MC2", "VDAC1", "SOD2", "CPT1A", "PDK4",
    ),
    "BCL2_Priming": (
        "BCL2",
    ),
}

CANONICAL_MODULE_ORDER: Tuple[str, ...] = (
    "Monocytic_CD36_Persister",
    "Escape_MCL1_BCL2A1",
    "OXPHOS_Mitochondrial",
    "BCL2_Priming",
)

HGNC_SYMBOL_ALIASES: Dict[str, str] = {
    "COXFA4": "NDUFA4",
    "ATP5G2": "ATP5MC2",
    "ATP5A1": "ATP5F1A",
    "NOXA": "PMAIP1",
    "PUMA": "BBC3",
    "CD11B": "ITGAM",
    "A1": "BCL2A1",
    "BCLXL": "BCL2L1",
    "BCL-XL": "BCL2L1",
}

# Frozen unit-L2 four-module ridge weights from count-deconfounded AML venetoclax retentions.
# Note: When both malignant substates share high marker positivity relative to bystanders
# (b_1 ~ b_2 >> b_3), two-moment conservation pins total retained malignant mass identically,
# explaining the near-collinearity (cosine ~ 0.99999946) between MIL+KL and Direct 2-comp.
FROZEN_PERSISTERSCOPE_WEIGHTS: Dict[str, Tuple[float, float, float, float]] = {
    "MIL_Plus_KL": (0.305614, -0.090885, 0.020356, -0.947590),
    "Direct_2Comp": (0.306048, -0.090317, 0.019609, -0.947519),
}


def normalize_gene_symbol(symbol: str) -> str:
    """Normalizes HGNC gene aliases and strips version suffixes."""
    clean = str(symbol).strip().upper().split(".")[0]
    return HGNC_SYMBOL_ALIASES.get(clean, clean)


def canonical_panel_manifest_sha256() -> str:
    """Returns deterministic SHA-256 digest of the canonical 32-gene 4-module specification."""
    payload = {
        "module_order": list(CANONICAL_MODULE_ORDER),
        "genes": {k: list(CANONICAL_4PATHWAY_GENES[k]) for k in CANONICAL_MODULE_ORDER},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _zscore_1d(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    return (arr - mu) / (sd if sd > 1e-10 else 1.0)


def fit_cohort_gene_standardizer(
    expression_by_gene: Mapping[str, Sequence[float]],
    n_samples: int,
) -> Dict[str, Tuple[float, float]]:
    """Computes frozen per-gene `(mean, sd)` statistics on a reference/training cohort (`n_samples >= 2`)."""
    if int(n_samples) < 2:
        raise ValueError("Fitting a reference gene standardizer requires n_samples >= 2.")
    stats: Dict[str, Tuple[float, float]] = {}
    for raw_sym, vals in expression_by_gene.items():
        sym = normalize_gene_symbol(raw_sym)
        arr = np.asarray(vals, dtype=np.float64).reshape(-1)
        if arr.size != n_samples:
            raise ValueError(f"Gene '{raw_sym}' has length {arr.size}, expected {n_samples}.")
        if np.all(np.isfinite(arr)) and sym not in stats:
            sd = float(np.std(arr))
            if sd > 1e-12:
                stats[sym] = (float(np.mean(arr)), sd)
    return stats


def compute_4module_pathway_scores(
    expression_by_gene: Mapping[str, Sequence[float]],
    n_samples: int,
    min_genes_per_multi_module: int = 3,
    require_complete_panel: bool = False,
    reference_gene_stats: Optional[Mapping[str, Tuple[float, float]]] = None,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Computes `(N, 4)` standardized pathway z-score matrix across the canonical 32-gene panel.

    By default requires at least `3` non-constant detected genes in each multi-gene module
    (and `1` for single-gene `BCL2_Priming`), or all 32/32 genes when `require_complete_panel=True`.
    When `reference_gene_stats` is provided, applies frozen training `(mean, sd)` so even single
    test specimens (`n_samples == 1`) can be scored without refitting cohort statistics.
    """
    if reference_gene_stats is None and int(n_samples) < 2:
        raise ValueError(
            "Within-cohort gene z-score standardization requires at least 2 samples (n_samples >= 2), "
            "or frozen training statistics via reference_gene_stats."
        )

    norm_expr: Dict[str, np.ndarray] = {}
    for raw_sym, vals in expression_by_gene.items():
        sym = normalize_gene_symbol(raw_sym)
        arr = np.asarray(vals, dtype=np.float64).reshape(-1)
        if arr.size != n_samples:
            raise ValueError(f"Gene '{raw_sym}' has length {arr.size}, expected {n_samples}.")
        if np.all(np.isfinite(arr)) and sym not in norm_expr:
            norm_expr[sym] = arr

    X = np.zeros((n_samples, 4), dtype=np.float64)
    matched: Dict[str, int] = {}
    for col_i, mod_name in enumerate(CANONICAL_MODULE_ORDER):
        genes = CANONICAL_4PATHWAY_GENES[mod_name]
        z_list: List[np.ndarray] = []
        for g in genes:
            if g not in norm_expr:
                continue
            if reference_gene_stats is not None:
                if g in reference_gene_stats:
                    mu_g, sd_g = reference_gene_stats[g]
                    z_list.append((norm_expr[g] - float(mu_g)) / max(float(sd_g), 1e-10))
            else:
                if np.std(norm_expr[g]) > 1e-12:
                    z_list.append(_zscore_1d(norm_expr[g]))

        matched[mod_name] = len(z_list)
        if require_complete_panel:
            req = len(genes)
        else:
            req = 1 if len(genes) == 1 else min(len(genes), int(min_genes_per_multi_module))
        if len(z_list) < req:
            raise ValueError(
                f"Module '{mod_name}' matched {len(z_list)}/{len(genes)} usable genes "
                f"(required >= {req}; pass min_genes_per_multi_module=1 only for exploratory partial panels)."
            )
        X[:, col_i] = np.mean(np.vstack(z_list), axis=0)
    return X, matched


def score_frozen_persisterscope(
    expression_by_gene: Mapping[str, Sequence[float]],
    n_samples: int,
    mode: str = "MIL_Plus_KL",
    min_genes_per_multi_module: int = 3,
    require_complete_panel: bool = False,
    reference_gene_stats: Optional[Mapping[str, Tuple[float, float]]] = None,
) -> Dict[str, object]:
    """Applies frozen PersisterScope 4-module AML venetoclax weights and returns coverage diagnostics."""
    if mode not in FROZEN_PERSISTERSCOPE_WEIGHTS:
        raise ValueError(f"Unknown mode '{mode}'. Choose from {list(FROZEN_PERSISTERSCOPE_WEIGHTS)}.")

    norm_present: Dict[str, np.ndarray] = {}
    for raw_sym, vals in expression_by_gene.items():
        sym = normalize_gene_symbol(raw_sym)
        arr = np.asarray(vals, dtype=np.float64).reshape(-1)
        if arr.size == n_samples and np.all(np.isfinite(arr)) and sym not in norm_present:
            norm_present[sym] = arr

    missing_by_mod: Dict[str, List[str]] = {}
    zero_var_by_mod: Dict[str, List[str]] = {}
    for mod_name in CANONICAL_MODULE_ORDER:
        genes = CANONICAL_4PATHWAY_GENES[mod_name]
        missing_by_mod[mod_name] = [g for g in genes if g not in norm_present]
        if reference_gene_stats is None:
            zero_var_by_mod[mod_name] = [
                g for g in genes if (g in norm_present) and (float(np.std(norm_present[g])) <= 1e-12)
            ]
        else:
            zero_var_by_mod[mod_name] = [
                g for g in genes if (g in norm_present) and (g not in reference_gene_stats)
            ]

    X_mod, matched = compute_4module_pathway_scores(
        expression_by_gene,
        n_samples,
        min_genes_per_multi_module=min_genes_per_multi_module,
        require_complete_panel=require_complete_panel,
        reference_gene_stats=reference_gene_stats,
    )
    w = np.asarray(FROZEN_PERSISTERSCOPE_WEIGHTS[mode], dtype=np.float64)
    scores = X_mod @ w
    std_scores = _zscore_1d(scores) if n_samples >= 2 else scores.copy()
    return {
        "scores": scores,
        "standardized_scores": std_scores,
        "module_matrix": X_mod,
        "weights_unit_l2": w,
        "matched_genes_per_module": matched,
        "total_matched_genes": int(sum(matched.values())),
        "missing_genes_per_module": missing_by_mod,
        "zero_variance_genes_per_module": zero_var_by_mod,
    }


def deconfound_two_compartment_retention(
    m_total_obs: np.ndarray,
    m_gated_obs: np.ndarray,
    pi_malignant: np.ndarray,
    b_malignant: float = 0.90,
    b_bystander: float = 0.05,
    r_max: Optional[float] = 1.5,
) -> np.ndarray:
    """Subtracts non-malignant bystander survival from dual-channel moments (Direct 2-comp.).

    Solves the 2x2 moment conservation system:
        pi_mal * r_mal + (1 - pi_mal) * r_bys = m_1
        b_mal * pi_mal * r_mal + b_bys * (1 - pi_mal) * r_bys = m_2
    Raises `ValueError` when `b_malignant == b_bystander` (rank-1 unidentifiable gate)
    or when `pi_malignant <= 0`.
    """
    gate_sep = float(b_malignant) - float(b_bystander)
    if abs(gate_sep) < 1e-8:
        raise ValueError(
            f"Two-compartment retention is unidentifiable when b_malignant ({b_malignant}) "
            f"equals b_bystander ({b_bystander}): the 2x2 moment operator has rank 1."
        )
    m1 = np.asarray(m_total_obs, dtype=np.float64)
    m2 = np.asarray(m_gated_obs, dtype=np.float64)
    pi_m = np.asarray(pi_malignant, dtype=np.float64)
    if np.any(pi_m <= 0.0) or np.any(pi_m >= 1.0 + 1e-12):
        raise ValueError("pi_malignant must lie strictly above 0 and at most 1.")
    if np.any(m1 < -1e-12) or np.any(m2 < -1e-12):
        raise ValueError("Observed moments m_total_obs and m_gated_obs must be non-negative.")

    r_mal = (m2 - float(b_bystander) * m1) / (pi_m * gate_sep)
    if r_max is None:
        return np.maximum(r_mal, 0.0)
    return np.clip(r_mal, 0.0, float(r_max))


class TranscriptomicDistiller:
    """Trains count-deconfounded 4-module bulk RNA ridge predictors from dual-channel screens."""

    def __init__(self, ridge_alpha: float = 1.0) -> None:
        self.ridge_alpha = float(ridge_alpha)
        self.weights_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        self.weights_unit_l2_: Optional[np.ndarray] = None

    @staticmethod
    def compute_mil_kl_malignant_targets(
        r_mil_3state: np.ndarray,
        moments_obs: np.ndarray,
        pi_dmso_3state: np.ndarray,
        b_gate_3state: np.ndarray,
        r_max: Optional[float] = 1.5,
        on_infeasible: str = "raise",
        return_audit: bool = False,
    ) -> np.ndarray | Tuple[np.ndarray, Dict[str, object]]:
        """Retracts 3-state MIL predictions onto observed count moments and extracts total malignant retention.

        `on_infeasible` controls behaviour when observed moments cannot be realized inside `[0, r_max]^3`:
          - `"raise"` (default): raises `ValueError` so infeasible observations never silently fall back
            to unprojected MIL predictions.
          - `"nan"`: records `np.nan` for infeasible specimens so callers can filter them explicitly.
          - `"fallback"`: falls back to unprojected `r_mil_3state` and logs fallback indices in the audit dict.
        """
        if on_infeasible not in ("raise", "nan", "fallback"):
            raise ValueError("on_infeasible must be 'raise', 'nan' or 'fallback'.")

        r_in = np.atleast_2d(np.asarray(r_mil_3state, dtype=np.float64))
        m_in = np.atleast_2d(np.asarray(moments_obs, dtype=np.float64))
        pi_in = np.atleast_2d(np.asarray(pi_dmso_3state, dtype=np.float64))
        b = np.asarray(b_gate_3state, dtype=np.float64).reshape(3)
        N = r_in.shape[0]
        if pi_in.shape == (1, 3) and N > 1:
            pi_in = np.broadcast_to(pi_in, (N, 3)).copy()
        if m_in.shape != (N, 2) or pi_in.shape != (N, 3):
            raise ValueError(f"Expected moments_obs ({N}, 2) and pi_dmso_3state ({N}, 3).")

        targets = np.zeros(N, dtype=np.float64)
        statuses: List[str] = []
        status_counts: Dict[str, int] = {}

        for i in range(N):
            pi = pi_in[i] / float(np.sum(pi_in[i]))
            mal_mass_init = float(pi[0] + pi[1])
            if mal_mass_init <= 1e-8:
                raise ValueError(f"Specimen {i} has zero baseline malignant proportion (pi_0 + pi_1 == 0).")

            ret = retract_onto_observed_moments(r_in[i], m_in[i], pi, b, r_max=r_max)
            if ret is not None and ret.converged:
                r_use = ret.r_star
                st = ret.status
                targets[i] = float((pi[0] * r_use[0] + pi[1] * r_use[1]) / mal_mass_init)
            else:
                st = "infeasible" if ret is None else "numerical_failure"
                if on_infeasible == "raise":
                    raise ValueError(
                        f"Specimen {i} observed moments {m_in[i].tolist()} are {st} under "
                        f"r_max={r_max}; pass on_infeasible='nan' or 'fallback' to handle explicitly."
                    )
                if on_infeasible == "nan":
                    targets[i] = np.nan
                else:
                    r_fb = r_in[i]
                    targets[i] = float((pi[0] * r_fb[0] + pi[1] * r_fb[1]) / mal_mass_init)
                    st = f"{st}_fallback"

            statuses.append(st)
            status_counts[st] = status_counts.get(st, 0) + 1

        if return_audit:
            return targets, {"per_specimen_status": statuses, "status_counts": status_counts}
        return targets

    def fit(self, module_matrix: np.ndarray, target_retention: np.ndarray) -> "TranscriptomicDistiller":
        X = np.atleast_2d(np.asarray(module_matrix, dtype=np.float64))
        y = np.asarray(target_retention, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(y)):
            raise ValueError("target_retention contains NaN/Inf; filter infeasible specimens before fitting.")
        x_mean = np.mean(X, axis=0)
        y_mean = float(np.mean(y))
        Xc = X - x_mean[None, :]
        yc = y - y_mean
        gram = Xc.T @ Xc + self.ridge_alpha * np.eye(X.shape[1], dtype=np.float64)
        w = np.linalg.solve(gram, Xc.T @ yc)
        self.weights_ = w
        self.intercept_ = float(y_mean - x_mean @ w)
        norm_w = float(np.linalg.norm(w))
        self.weights_unit_l2_ = w / norm_w if norm_w > 1e-12 else w.copy()
        return self

    def predict(self, module_matrix: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("Call fit() before predict().")
        X = np.atleast_2d(np.asarray(module_matrix, dtype=np.float64))
        return self.intercept_ + X @ self.weights_
