# -*- coding: utf-8 -*-
"""Core typed data structures for PersisterScope."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Tuple
import numpy as np


class EpistemicState(str, Enum):
    """Discrete epistemic state assigned by polyhedral linear-programming certification."""

    CERTIFIED_POSITIVE = "certified_positive"
    CERTIFIED_NEGATIVE = "certified_negative"
    UNCERTIFIED_ABSTAINED = "uncertified_abstained"
    INCOMPATIBLE_CONFLICT = "incompatible_conflict"
    SOLVER_UNRESOLVED = "solver_unresolved"


class AssumptionSet(str, Enum):
    """Four-set partial-identification lattice for subpopulation certification."""

    C_M = "C_M"        # Single-mixture (or unshared) measurement slabs alone
    C_MS = "C_MS"      # Bounded cross-mixture response sharing (|r_{p,k} - r_bar_k| <= eps)
    C_MP = "C_MP"      # Measurement slabs + explicit prior box bounds
    C_MSP = "C_MSP"    # Measurement slabs + bounded cross-mixture sharing + explicit prior box bounds


@dataclass(frozen=True)
class KLRetractionResult:
    """Output of constant-moment Kullback-Leibler retraction."""

    r_star: np.ndarray
    lambda_star: np.ndarray
    moments_target: np.ndarray
    moments_achieved: np.ndarray
    moment_linf_residual: float
    kkt_stationarity_residual: float
    kl_divergence: float
    newton_iterations: int
    tangent_projector: np.ndarray
    converged: bool = True
    status: str = "converged_interior"


@dataclass(frozen=True)
class FarkasConflictWitness:
    """Phase-I Farkas dual certificate diagnosing structural incompatibility.

    When `is_infeasible` is `True`, `measurement_weights` (`y_ub >= 0` on `G_ub x <= h_ub`)
    and `equality_weights` (`nu_eq` on `A_eq x == b_eq`) share a common L1 normalization
    (`sum(y_ub) + sum(|nu_eq|) == 1` when constraints are active) so callers can verify the
    positive dual contradiction margin directly without re-running an LP solver.
    """

    is_infeasible: bool
    dual_contradiction_margin: float
    measurement_weights: np.ndarray
    conflicting_constraint_indices: Tuple[int, ...]
    min_inflation_alpha: Optional[float] = None
    inflation_status: str = "finite"
    constraint_labels: Tuple[str, ...] = ()
    equality_weights: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))


@dataclass(frozen=True)
class ContrastCertificate:
    """Worst-case polyhedral bounds and epistemic classification for a linear query."""

    query_name: str
    assumption_set: AssumptionSet
    state: EpistemicState
    certified_sign: int
    lower_bound: Optional[float]
    upper_bound: Optional[float]
    primal_lower: Optional[float]
    primal_upper: Optional[float]
    indifference_margin: float
    dual_padding: float
    primal_dual_gap: float
    critical_flip_radius: Optional[float] = None
    critical_flip_radius_unbounded: bool = False
    min_feasibility_eps: Optional[float] = None
    farkas_witness: Optional[FarkasConflictWitness] = None
    target_scope: str = "pool_0"
    has_verified_positive_witness: bool = False
    has_verified_negative_witness: bool = False


@dataclass(frozen=True)
class MixturePoolObservation:
    """Observed aggregate measurements for one mixture or specimen."""

    pool_id: str
    operator: np.ndarray       # (m_rows, K) non-negative zero-dose-anchored weight rows
    y_obs: np.ndarray          # (m_rows,) observed normalized aggregate retentions
    half_width: np.ndarray     # (m_rows,) calibrated noise half-widths h_i >= 0
    noise_sd: Optional[np.ndarray] = None


@dataclass(frozen=True)
class CandidatePool:
    """Candidate follow-up measurement action for experimental design."""

    action_id: str
    weight_vector: np.ndarray  # (K,) measurement row a_j
    half_width: float          # pre-assay calibrated slab half-width h_j
    noise_sd: float            # predictive observation noise SD sigma_j
    cost: int = 1


@dataclass(frozen=True)
class LinearQuery:
    """Target scientific contrast g_q(r) = c_q^T r - offset."""

    name: str
    contrast: np.ndarray       # (K,) vector c_q
    offset: float = 0.0        # scalar offset b_q
    margin: float = 0.0        # clinical indifference margin tau_q >= 0
    weight: float = 1.0        # query priority weight omega_q > 0


@dataclass(frozen=True)
class PlanningDecision:
    """Selected follow-up experiment and full candidate utility breakdown."""

    policy: str
    selected_index: int
    selected_action_id: Optional[str]
    selected_score: float
    candidate_scores: np.ndarray
    step1_immediate_gains: np.ndarray
    compatibility_probs: np.ndarray
    unresolved_queries: Tuple[str, ...]
    elapsed_ms: float
    metadata: Dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class CombinationEnvelopeResult:
    """Independent rectangular bilinear monotherapy bounds and critical antagonism tolerance."""

    malignant_upper_bliss: float
    healthy_lower_bliss: float
    critical_antagonism_multiplier: float
    guaranteed_under_bliss_independence: bool

    @property
    def guaranteed_pre_assay(self) -> bool:
        return self.guaranteed_under_bliss_independence


@dataclass(frozen=True)
class DoseWindowAuditResult:
    """Concentration-series window audit with unbound plasma exposure filtering."""

    drug_id: str
    selective_concentrations: Tuple[float, ...]
    optimal_submaximal_dose: Optional[float]
    lowest_selective_dose: Optional[float]
    healthy_retention_gain_vs_cmax: Optional[float]
    passes_total_cmax: Optional[bool]
    passes_unbound_cmax: Optional[bool]
    fu_media: Optional[float]


@dataclass(frozen=True)
class TriageCalibrationResult:
    """Two-stage blood-first grey-zone calibration summary."""

    threshold_center: float
    grey_zone_half_width: float
    direct_blood_fraction: float
    referral_fraction: float
    direct_blood_concordance: Optional[float]
    two_stage_concordance: float
    n_direct: int = 0
    n_referred: int = 0
    evaluation_mode: str = "in_sample"


@dataclass(frozen=True)
class PlasticityBoundResult:
    """Conditional (1 - alpha) Clopper-Pearson lower bound on excess cellular state transitions."""

    lower_bound: float
    point_excess: float
    per_state_excess: np.ndarray
    survival_floor: float
    max_expansion: float
    confidence_level: float = 0.95

    @property
    def lower_bound_95(self) -> float:
        return self.lower_bound

    @property
    def per_state_excess_95(self) -> np.ndarray:
        return self.per_state_excess
