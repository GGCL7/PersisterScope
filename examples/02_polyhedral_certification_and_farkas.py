#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Example 02: Assumption-attributed polyhedral certification & Farkas conflict diagnosis."""

import numpy as np

from persisterscope import (
    AssumptionSet,
    LinearQuery,
    MixturePoolObservation,
    PolyhedralCertifier,
)


def main() -> None:
    # Four-state system: States 0 and 1 share a surface marker (b = [1, 1, 0, 0])
    # True underlying retentions: r_true = [0.25, 0.75, 0.80, 0.60] => r_0 - r_1 = -0.50
    r_true = np.array([0.25, 0.75, 0.80, 0.60], dtype=np.float64)
    b_gate = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)

    def make_pool(name: str, pi: list[float], shift: float = 0.0) -> MixturePoolObservation:
        pi_v = np.asarray(pi, dtype=np.float64)
        op = np.vstack([pi_v, pi_v * b_gate])
        y = op @ np.clip(r_true + shift, 0.0, 1.5)
        return MixturePoolObservation(name, op, y, half_width=np.array([0.02, 0.02]))

    pool_single = make_pool("balanced_pool", [0.25, 0.25, 0.25, 0.25])
    pool_enriched_0 = make_pool("enriched_state0", [0.65, 0.10, 0.15, 0.10])
    pool_enriched_1 = make_pool("enriched_state1", [0.10, 0.65, 0.15, 0.10])

    query = LinearQuery(name="r_0_minus_r_1", contrast=np.array([1.0, -1.0, 0.0, 0.0]), margin=0.0)
    certifier = PolyhedralCertifier(num_states=4, r_max=1.5)

    # 1. Single rank-2 mixture abstains safely on shared-gate contrast
    c_single = certifier.certify_query([pool_single], query, AssumptionSet.C_M)
    print(
        f"[Single Pool C_M]   state={c_single.state.value}, "
        f"bounds=[{c_single.lower_bound:.3f}, {c_single.upper_bound:.3f}]"
    )

    # 2. Multi-mixture bounded sharing C_MS(eps=0.055) certifies r_0 < r_1 with critical flip radius h_crit
    c_multi = certifier.certify_query(
        [pool_single, pool_enriched_0, pool_enriched_1],
        query,
        AssumptionSet.C_MS,
        sharing_eps=0.055,
    )
    print(
        f"[Multi-Pool C_MS]   state={c_multi.state.value}, sign={c_multi.certified_sign}, "
        f"bounds=[{c_multi.lower_bound:.3f}, {c_multi.upper_bound:.3f}], "
        f"h_crit={c_multi.critical_flip_radius:.4f}"
    )

    # 3. Non-additive cross-talk conflict triggers Phase-I Farkas witness & minimum inflation alpha*
    pool_non_additive = MixturePoolObservation(
        "synergistic_pool",
        pool_enriched_0.operator,
        y_obs=pool_enriched_0.y_obs + np.array([0.28, 0.24]),
        half_width=np.array([0.02, 0.02]),
    )
    c_conflict = certifier.certify_query(
        [pool_single, pool_enriched_0, pool_non_additive],
        query,
        AssumptionSet.C_MS,
        sharing_eps=0.02,
    )
    assert c_conflict.farkas_witness is not None
    print(
        f"[Farkas Conflict]   state={c_conflict.state.value}, "
        f"min_inflation_alpha*={c_conflict.farkas_witness.min_inflation_alpha:.3f}x"
    )


if __name__ == "__main__":
    main()
