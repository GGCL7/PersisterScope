#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Example 04: Fixed-composition primary biopsy batch active well selection (`S6`)."""

from pathlib import Path
import numpy as np
import pandas as pd

from persisterscope import BoundaryActiveSelector


def main() -> None:
    csv_path = Path(__file__).parent / "data" / "biopsy_candidates_demo.csv"
    df = pd.read_csv(csv_path)
    feat_cols = [c for c in df.columns if c.startswith("feat_")]

    selector = BoundaryActiveSelector(threshold=0.16, ridge_lambda=0.12, exploration_beta=0.35)
    result = selector.select_batch(
        drug_embeddings=df[feat_cols].to_numpy(dtype=np.float64),
        prior_means=df["prior_mean"].to_numpy(dtype=np.float64),
        prior_sds=df["prior_sd"].to_numpy(dtype=np.float64),
        budget=4,
        candidate_ids=df["well_id"].tolist(),
    )

    print("[S6 Boundary-Active Biopsy Well Selection (33% Plate Budget)]")
    for rank, (wid, sc) in enumerate(zip(result["selected_ids"], result["acquisition_scores"]), start=1):
        print(f"  {rank}. {wid:<16s}  acquisition_score = {sc:.4f}")


if __name__ == "__main__":
    main()
