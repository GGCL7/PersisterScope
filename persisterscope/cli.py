# -*- coding: utf-8 -*-
"""Command-line interface for PersisterScope."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from persisterscope.certification import PolyhedralCertifier
from persisterscope.counts import fit_plate_counts_table
from persisterscope.planning import BoundaryActiveSelector, TwoStepProjectionPlanner
from persisterscope.retraction import retract_kl_constant_moment
from persisterscope.transcriptomics import score_frozen_persisterscope
from persisterscope.translational import (
    audit_dose_windows,
    conditional_plasticity_lower_bound,
    unbound_media_fraction,
)
from persisterscope.types import (
    AssumptionSet,
    CandidatePool,
    LinearQuery,
    MixturePoolObservation,
)


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively converts NaN/Inf and NumPy scalars into strict RFC 8259 JSON primitives."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_for_json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _dumps_strict_json(payload: Any) -> str:
    return json.dumps(_sanitize_for_json(payload), indent=2, allow_nan=False)


def _cmd_fit_counts(args: argparse.Namespace) -> int:
    res = fit_plate_counts_table(
        args.input,
        latent_dim=int(args.latent_dim),
        strict_convergence=not bool(args.allow_nonconverged),
    )
    cal = res["calibration"]
    payload = {
        "num_specimens": len(res["specimen_ids"]),  # type: ignore[arg-type]
        "drugs": res["drug_ids"],
        "estimated_gate_positivities": [round(float(x), 4) for x in cal.b_gate],  # type: ignore[attr-defined]
        "vehicle_jacobian_rank": int(cal.jacobian_rank),  # type: ignore[attr-defined]
        "required_jacobian_rank": int(cal.required_jacobian_rank),  # type: ignore[attr-defined]
        "is_locally_identifiable": bool(cal.is_locally_identifiable),  # type: ignore[attr-defined]
        "optimizer_converged": bool(res["optimizer_converged"]),
        "response_optimizer_iterations": int(res["response_optimizer_iterations"]),  # type: ignore[arg-type]
        "response_optimizer_evaluations": int(res["response_optimizer_evaluations"]),  # type: ignore[arg-type]
        "max_zero_dose_deviation": float(res["max_zero_dose_deviation"]),  # type: ignore[arg-type]
    }
    txt = _dumps_strict_json(payload)
    if args.output:
        Path(args.output).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0 if bool(res["optimizer_converged"]) or bool(args.allow_nonconverged) else 2


def _cmd_retract_kl(args: argparse.Namespace) -> int:
    r_base = np.array([float(x) for x in args.r_base.split(",")], dtype=np.float64)
    delta = np.array([float(x) for x in args.delta.split(",")], dtype=np.float64)
    pi = np.array([float(x) for x in args.pi.split(",")], dtype=np.float64)
    b = np.array([float(x) for x in args.b_gate.split(",")], dtype=np.float64)
    res = retract_kl_constant_moment(r_base, delta, pi, b)
    payload = {
        "status": res.status,
        "converged": res.converged,
        "r_star": res.r_star.tolist(),
        "lambda_star": res.lambda_star.tolist(),
        "moments_target": res.moments_target.tolist(),
        "moments_achieved": res.moments_achieved.tolist(),
        "moment_linf_residual": res.moment_linf_residual,
        "kkt_stationarity_residual": res.kkt_stationarity_residual,
        "newton_iterations": res.newton_iterations,
    }
    print(_dumps_strict_json(payload))
    return 0 if res.converged else 2


def _load_pools_and_queries(spec: Dict[str, object]):
    K = int(spec["num_states"])  # type: ignore[arg-type]
    pools = [
        MixturePoolObservation(
            pool_id=str(p["pool_id"]),
            operator=np.asarray(p["operator"], dtype=np.float64),
            y_obs=np.asarray(p["y_obs"], dtype=np.float64),
            half_width=np.asarray(p["half_width"], dtype=np.float64),
            noise_sd=None if "noise_sd" not in p else np.asarray(p["noise_sd"], dtype=np.float64),
        )
        for p in spec["pools"]  # type: ignore[union-attr]
    ]
    queries = [
        LinearQuery(
            name=str(q["name"]),
            contrast=np.asarray(q["contrast"], dtype=np.float64),
            offset=float(q.get("offset", 0.0)),
            margin=float(q.get("margin", 0.0)),
            weight=float(q.get("weight", 1.0)),
        )
        for q in spec["queries"]  # type: ignore[union-attr]
    ]
    candidates = [
        CandidatePool(
            action_id=str(c["action_id"]),
            weight_vector=np.asarray(c["weight_vector"], dtype=np.float64),
            half_width=float(c["half_width"]),
            noise_sd=float(c.get("noise_sd", 0.5 * float(c["half_width"]))),
            cost=int(c.get("cost", 1)),
        )
        for c in spec.get("candidates", [])  # type: ignore[union-attr]
    ]
    return K, pools, queries, candidates


def _load_prior_bounds(spec: Dict[str, object]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if "prior_bounds" in spec and spec["prior_bounds"] is not None:
        pb = spec["prior_bounds"]  # type: ignore[assignment]
        if isinstance(pb, dict) and "lower" in pb and "upper" in pb:
            return (
                np.asarray(pb["lower"], dtype=np.float64),
                np.asarray(pb["upper"], dtype=np.float64),
            )
    return None


def _cmd_certify(args: argparse.Namespace) -> int:
    spec = json.loads(Path(args.input).read_text(encoding="utf-8"))
    K, pools, queries, _ = _load_pools_and_queries(spec)
    json_prior = _load_prior_bounds(spec)
    certifier = PolyhedralCertifier(num_states=K, r_max=float(spec.get("r_max", 1.5)))
    aset = AssumptionSet(args.assumption_set)

    prior_bounds = json_prior
    if args.prior_lower or args.prior_upper:
        if not (args.prior_lower and args.prior_upper):
            raise ValueError("Both --prior-lower and --prior-upper must be supplied together.")
        prior_bounds = (
            np.array([float(x) for x in args.prior_lower.split(",")], dtype=np.float64),
            np.array([float(x) for x in args.prior_upper.split(",")], dtype=np.float64),
        )
    if aset in (AssumptionSet.C_MP, AssumptionSet.C_MSP) and prior_bounds is None:
        raise ValueError(
            f"{aset.value} requires prior box bounds via --prior-lower/--prior-upper "
            f"or a 'prior_bounds': {{'lower': [...], 'upper': [...]}} block in the input JSON."
        )

    t_arg = str(args.target_pool).strip()
    target_pool_idx: Optional[int] = None if t_arg.lower() in ("none", "weighted_mean", "mean") else int(t_arg)

    out_rows = []
    for q in queries:
        c = certifier.certify_query(
            pools,
            q,
            assumption_set=aset,
            target_pool_index=target_pool_idx,
            sharing_eps=float(args.sharing_eps),
            prior_bounds=prior_bounds,
        )
        row: Dict[str, Any] = {
            "query": c.query_name,
            "target_scope": c.target_scope,
            "assumption_set": c.assumption_set.value,
            "state": c.state.value,
            "certified_sign": c.certified_sign,
            "lower_bound": c.lower_bound,
            "upper_bound": c.upper_bound,
            "critical_flip_radius": c.critical_flip_radius,
            "critical_flip_radius_unbounded": c.critical_flip_radius_unbounded,
            "min_feasibility_eps": c.min_feasibility_eps,
            "has_verified_positive_witness": c.has_verified_positive_witness,
            "has_verified_negative_witness": c.has_verified_negative_witness,
        }
        if c.farkas_witness is not None:
            row["min_inflation_alpha"] = c.farkas_witness.min_inflation_alpha
            row["inflation_status"] = c.farkas_witness.inflation_status
            row["dual_contradiction_margin"] = c.farkas_witness.dual_contradiction_margin
            row["conflicting_constraints"] = list(c.farkas_witness.constraint_labels)
            if c.farkas_witness.equality_weights.size > 0:
                row["equality_weights"] = c.farkas_witness.equality_weights.tolist()
        out_rows.append(row)

    txt = _dumps_strict_json(out_rows)
    if args.output:
        Path(args.output).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


def _cmd_plan_pools(args: argparse.Namespace) -> int:
    spec = json.loads(Path(args.input).read_text(encoding="utf-8"))
    K, pools, queries, candidates = _load_pools_and_queries(spec)
    if not candidates:
        raise ValueError("Input JSON must contain a non-empty 'candidates' list for planning.")

    # Stack revealed observations under exact shared-state geometry (eps = 0), preserving explicit noise_sd
    all_have_sd = all(p.noise_sd is not None for p in pools)
    sd_list = [
        (0.5 * np.ravel(p.half_width) if p.noise_sd is None else np.ravel(p.noise_sd))
        for p in pools
    ]
    history = MixturePoolObservation(
        pool_id="history",
        operator=np.vstack([np.atleast_2d(p.operator) for p in pools]),
        y_obs=np.concatenate([np.ravel(p.y_obs) for p in pools]),
        half_width=np.concatenate([np.ravel(p.half_width) for p in pools]),
        noise_sd=np.concatenate(sd_list),
    )
    planner = TwoStepProjectionPlanner(num_states=K, r_max=float(spec.get("r_max", 1.5)))
    dec = planner.select_next_experiment(
        history=history,
        candidates=candidates,
        queries=queries,
        remaining_budget=int(args.budget),
        policy=args.policy,
    )
    payload = {
        "policy": dec.policy,
        "sharing_regime": "exact_shared_state_eps_0",
        "history_noise_sd_source": "explicit" if all_have_sd else "half_width_halved_default",
        "all_queries_certified": bool(dec.metadata.get("all_queries_certified", False)),
        "selected_action_id": dec.selected_action_id,
        "selected_score": dec.selected_score,
        "unresolved_queries": list(dec.unresolved_queries),
        "elapsed_ms": round(dec.elapsed_ms, 3),
        "candidate_scores": {
            cid: float(sc)
            for cid, sc in zip(dec.metadata["affordable_action_ids"], dec.candidate_scores)  # type: ignore[arg-type]
        },
    }
    txt = _dumps_strict_json(payload)
    if args.output:
        Path(args.output).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


def _cmd_select_wells(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.input)
    feat_cols = [c for c in df.columns if c.startswith("feat_")]
    if not feat_cols:
        raise ValueError("CSV must include embedding columns named 'feat_0', 'feat_1', ...")
    selector = BoundaryActiveSelector(threshold=float(args.threshold))
    res = selector.select_batch(
        drug_embeddings=df[feat_cols].to_numpy(dtype=np.float64),
        prior_means=df["prior_mean"].to_numpy(dtype=np.float64),
        prior_sds=df["prior_sd"].to_numpy(dtype=np.float64),
        budget=int(args.budget),
        candidate_ids=df["well_id"].astype(str).tolist(),
    )
    payload = {
        "budget": int(args.budget),
        "threshold": float(args.threshold),
        "selected_ids": res["selected_ids"],
        "acquisition_scores": [float(x) for x in res["acquisition_scores"]],  # type: ignore[union-attr]
    }
    txt = _dumps_strict_json(payload)
    if args.output:
        Path(args.output).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


def _cmd_score_rna(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.input, index_col=0)
    upper_idx = {str(x).strip().upper() for x in df.index}
    if "CD36" in upper_idx or "BCL2" in upper_idx:
        sample_ids = [str(c) for c in df.columns]
        expr_map = {str(gene): df.loc[gene].to_numpy(dtype=np.float64) for gene in df.index}
    else:
        sample_ids = [str(i) for i in df.index]
        expr_map = {str(col): df[col].to_numpy(dtype=np.float64) for col in df.columns}

    out = score_frozen_persisterscope(
        expr_map,
        n_samples=len(sample_ids),
        mode=args.mode,
        min_genes_per_multi_module=int(args.min_genes_per_module),
        require_complete_panel=bool(args.require_complete_panel),
    )
    res_df = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "persisterscope_score": out["scores"],
            "persisterscope_zscore": out["standardized_scores"],
            "matched_panel_genes": out["total_matched_genes"],
        }
    )
    if args.output:
        res_df.to_csv(args.output, index=False)
    print(res_df.to_string(index=False))
    return 0


def _cmd_audit_pk(args: argparse.Namespace) -> int:
    fu_med = unbound_media_fraction(float(args.fu_plasma), serum_fraction=float(args.serum_fraction))
    audit = audit_dose_windows(
        drug_id=args.drug,
        concentrations=[float(x) for x in args.doses.split(",")],
        malignant_mean=[float(x) for x in args.mal_mean.split(",")],
        malignant_se=[float(x) for x in args.mal_se.split(",")],
        healthy_mean=[float(x) for x in args.healthy_mean.split(",")],
        healthy_se=[float(x) for x in args.healthy_se.split(",")],
        cmax_plasma=float(args.cmax_plasma),
        fu_plasma=float(args.fu_plasma),
        serum_fraction=float(args.serum_fraction),
    )
    payload = {
        "drug_id": audit.drug_id,
        "selective_concentrations": list(audit.selective_concentrations),
        "optimal_submaximal_dose": audit.optimal_submaximal_dose,
        "lowest_selective_dose": audit.lowest_selective_dose,
        "fu_media": round(fu_med, 6),
        "passes_total_cmax": audit.passes_total_cmax,
        "passes_unbound_cmax": audit.passes_unbound_cmax,
    }
    print(_dumps_strict_json(payload))
    return 0


def _cmd_plasticity(args: argparse.Namespace) -> int:
    c0 = [int(x) for x in args.baseline_counts.split(",")]
    ct = [int(x) for x in args.treated_counts.split(",")]
    res = conditional_plasticity_lower_bound(
        c0,
        ct,
        survival_floor=float(args.survival_floor),
        max_expansion=float(args.max_expansion),
        alpha=float(args.alpha),
    )
    payload = {
        "confidence_level": round(res.confidence_level, 6),
        "lower_bound": round(res.lower_bound, 6),
        "lower_bound_95": round(res.lower_bound_95, 6) if abs(res.confidence_level - 0.95) < 1e-9 else None,
        "point_excess": round(res.point_excess, 6),
        "per_state_excess": [round(float(x), 6) for x in res.per_state_excess],
        "survival_floor": res.survival_floor,
        "max_expansion": res.max_expansion,
    }
    print(_dumps_strict_json(payload))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="persisterscope",
        description="PersisterScope: Identifiability-aware learning, polyhedral certification and two-step experimental design",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_fit = sub.add_parser("fit-counts", help="Calibrate vehicle controls and fit zero-dose dual-channel count model")
    p_fit.add_argument("--input", required=True, help="CSV of dual-channel integer well counts with DMSO controls")
    p_fit.add_argument("--latent-dim", type=int, default=8, help="Bilinear latent projection dimension")
    p_fit.add_argument("--allow-nonconverged", action="store_true", help="Do not fail if optimizer hits iteration limit")
    p_fit.add_argument("--output", default="", help="Optional path to save calibration summary JSON")
    p_fit.set_defaults(func=_cmd_fit_counts)

    p_kl = sub.add_parser("retract-kl", help="Run exact constant-moment two-multiplier KL retraction")
    p_kl.add_argument("--r-base", required=True, help="Comma-separated base state retentions, e.g. 0.45,0.55,0.90")
    p_kl.add_argument("--delta", required=True, help="Comma-separated prior log-shifts, e.g. -0.5,0.6,0.0")
    p_kl.add_argument("--pi", required=True, help="Comma-separated calibrated DMSO proportions, e.g. 0.35,0.35,0.30")
    p_kl.add_argument("--b-gate", required=True, help="Comma-separated marker positivities, e.g. 0.92,0.88,0.04")
    p_kl.set_defaults(func=_cmd_retract_kl)

    p_cert = sub.add_parser("certify", help="Certify subpopulation contrasts and diagnose Farkas conflicts")
    p_cert.add_argument("--input", required=True, help="Path to JSON specification of pools and linear queries")
    p_cert.add_argument("--assumption-set", default="C_MS", choices=["C_M", "C_MS", "C_MP", "C_MSP"])
    p_cert.add_argument("--target-pool", default="0", help="Target pool index (e.g. 0) or 'weighted_mean'")
    p_cert.add_argument("--sharing-eps", type=float, default=0.055, help="Cross-pool sharing tolerance epsilon")
    p_cert.add_argument("--prior-lower", default="", help="Optional comma-separated lower prior bounds for C_MP/C_MSP")
    p_cert.add_argument("--prior-upper", default="", help="Optional comma-separated upper prior bounds for C_MP/C_MSP")
    p_cert.add_argument("--output", default="", help="Optional path to save output JSON")
    p_cert.set_defaults(func=_cmd_certify)

    p_plan = sub.add_parser("plan-pools", help="Select next follow-up mixture via two-step convex-hull projection")
    p_plan.add_argument("--input", required=True, help="Path to JSON specification with pools, candidates and queries")
    p_plan.add_argument("--policy", default="P2", choices=["P2", "Po", "Pw", "P1"])
    p_plan.add_argument("--budget", type=int, default=4, help="Remaining experimental budget units")
    p_plan.add_argument("--output", default="", help="Optional path to save decision JSON")
    p_plan.set_defaults(func=_cmd_plan_pools)

    p_wells = sub.add_parser("select-wells", help="Select batch of sparse primary biopsy wells via boundary-active S6")
    p_wells.add_argument("--input", required=True, help="CSV of candidate wells (well_id, prior_mean, prior_sd, feat_*)")
    p_wells.add_argument("--budget", type=int, required=True, help="Number of wells to select")
    p_wells.add_argument("--threshold", type=float, default=0.16, help="Selectivity score boundary tau")
    p_wells.add_argument("--output", default="", help="Optional path to save selected batch JSON")
    p_wells.set_defaults(func=_cmd_select_wells)

    p_rna = sub.add_parser("score-rna", help="Compute frozen 32-gene 4-module PersisterScope transcriptomic scores")
    p_rna.add_argument("--input", required=True, help="CSV of expression matrix (32 canonical genes)")
    p_rna.add_argument("--mode", default="MIL_Plus_KL", choices=["MIL_Plus_KL", "Direct_2Comp"])
    p_rna.add_argument("--min-genes-per-module", type=int, default=3, help="Min detected genes per multi-gene module")
    p_rna.add_argument("--require-complete-panel", action="store_true", help="Require all 32/32 canonical genes")
    p_rna.add_argument("--output", default="", help="Optional path to save scored CSV")
    p_rna.set_defaults(func=_cmd_score_rna)

    p_pk = sub.add_parser("audit-pk", help="Audit multi-dose selective windows against unbound human plasma Cmax")
    p_pk.add_argument("--drug", required=True)
    p_pk.add_argument("--doses", required=True, help="Comma-separated doses (uM)")
    p_pk.add_argument("--mal-mean", required=True, help="Comma-separated malignant retentions")
    p_pk.add_argument("--mal-se", required=True, help="Comma-separated malignant SEs")
    p_pk.add_argument("--healthy-mean", required=True, help="Comma-separated healthy retentions")
    p_pk.add_argument("--healthy-se", required=True, help="Comma-separated healthy SEs")
    p_pk.add_argument("--cmax-plasma", type=float, required=True, help="Peak total human plasma Cmax (uM)")
    p_pk.add_argument("--fu-plasma", type=float, required=True, help="Unbound drug fraction in undiluted human plasma")
    p_pk.add_argument("--serum-fraction", type=float, default=0.10, help="Culture serum dilution fraction (default 0.10)")
    p_pk.set_defaults(func=_cmd_audit_pk)

    p_plas = sub.add_parser(
        "plasticity-bound",
        help="Compute conditional Clopper-Pearson lower bound L_{1-alpha}(s; g_max) on state transitions",
    )
    p_plas.add_argument("--baseline-counts", required=True, help="Comma-separated baseline state cell counts")
    p_plas.add_argument("--treated-counts", required=True, help="Comma-separated post-treatment state cell counts")
    p_plas.add_argument("--survival-floor", type=float, required=True, help="Overall surviving cell fraction floor s")
    p_plas.add_argument("--max-expansion", type=float, default=1.0, help="Max descendants per baseline cell g_max")
    p_plas.add_argument("--alpha", type=float, default=0.05, help="Family-wise error rate alpha (default 0.05 for 95%% bound)")
    p_plas.set_defaults(func=_cmd_plasticity)

    return parser


def _normalize_negative_vector_args(argv: Sequence[str]) -> List[str]:
    """Allows comma-separated vectors starting with a minus sign (e.g. `--delta -0.5,0.5,0.0`)."""
    import re

    num_vec_pat = re.compile(r"^-[0-9.]")
    out: List[str] = []
    i = 0
    tokens = list(argv)
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("--") and "=" not in tok and (i + 1 < len(tokens)) and num_vec_pat.match(tokens[i + 1]):
            out.append(f"{tok}={tokens[i + 1]}")
            i += 2
        else:
            out.append(tok)
            i += 1
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(_normalize_negative_vector_args(raw_argv))
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
