"""Tests for strict chronological walk-forward isolation and match_id grouping."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest import (
    compute_regression_metrics,
    generate_walk_forward_folds,
    parse_total_games_from_score,
    run_walk_forward_backtest,
)


def _make_synthetic_matches() -> pd.DataFrame:
    rows = []
    # Create 4 months of synthetic matches (2 matches per month)
    specs = [
        (1, 20240110, "A", "B", 10, 60, 4, 60),
        (2, 20240120, "C", "D", 8, 65, 5, 65),
        (3, 20240210, "A", "C", 12, 70, 6, 70),
        (4, 20240220, "B", "D", 7, 60, 3, 60),
        (5, 20240310, "A", "D", 9, 64, 4, 64),
        (6, 20240320, "B", "C", 6, 60, 7, 60),
        (7, 20240410, "A", "B", 11, 70, 5, 70),
        (8, 20240420, "C", "D", 10, 68, 6, 68),
    ]
    for mnum, dt, w, l, wa, ws, la, ls in specs:
        rows.append(
            {
                "match_id": f"2024-{mnum}_1",
                "Date": pd.to_datetime(str(dt), format="%Y%m%d"),
                "tourney_id": f"2024-{mnum}",
                "tourney_name": "Test Open",
                "round": "R32",
                "round_rank": 8,
                "match_num": 1,
                "Surface": "Hard",
                "Indoor": 0,
                "Indoor_Code": "O",
                "Surface_Type": "Hard_O",
                "best_of": 3,
                "score": "6-4 6-4",
                "winner_name": w,
                "loser_name": l,
                "winner_ht": 190.0 if mnum <= 4 else np.nan,
                "loser_ht": 184.0 if mnum <= 4 else 212.0,
                "winner_hand_clean": "R",
                "loser_hand_clean": "L",
                "w_ace": float(wa),
                "w_svpt": float(ws),
                "l_ace": float(la),
                "l_svpt": float(ls),
                "w_SvGms": 10.0,
                "l_SvGms": 10.0,
                "is_retirement": False,
                "is_walkover_or_def": False,
            }
        )
    return pd.DataFrame(rows)


def test_walk_forward_folds_never_leak_match_id_or_future_dates():
    df = _make_synthetic_matches()
    folds = generate_walk_forward_folds(df, min_train_months=2)
    assert len(folds) == 2  # 2024-03 and 2024-04

    date_by_id = dict(zip(df["match_id"], df["Date"]))
    for fold in folds:
        train_set = set(fold.train_match_ids)
        test_set = set(fold.test_match_ids)
        assert train_set.isdisjoint(test_set)
        max_train_dt = max(date_by_id[mid] for mid in train_set)
        min_test_dt = min(date_by_id[mid] for mid in test_set)
        assert max_train_dt < fold.cutoff_date <= min_test_dt


def test_walk_forward_backtest_keeps_pairs_together_and_fits_height_median_on_train():
    df = _make_synthetic_matches()
    oos = run_walk_forward_backtest(
        df,
        min_train_months=2,
        rf_params={"n_estimators": 10, "max_depth": 4, "random_state": 42},
    )

    # Every match_id in OOS must appear with BOTH sides (2 rows)
    counts = oos.groupby(["fold_month", "match_id"]).size()
    assert (counts == 2).all()

    # In fold 2024-03, test rows have 212cm loser heights, which must NOT alter train median (187.0)
    fold_mar = oos[oos["fold_month"] == "2024-03"]
    assert np.allclose(fold_mar["height_median_train"], 187.0)

    # Adding an extreme future match in 2024-05 must NOT change 2024-03 OOS predictions
    future_row = df.iloc[-1:].copy()
    future_row["match_id"] = "2024-99_1"
    future_row["Date"] = pd.to_datetime("20240515", format="%Y%m%d")
    future_row["w_ace"] = 45.0
    df_with_future = pd.concat([df, future_row], ignore_index=True)

    oos_future = run_walk_forward_backtest(
        df_with_future,
        min_train_months=2,
        rf_params={"n_estimators": 10, "max_depth": 4, "random_state": 42},
    )
    mar_orig = oos[oos["fold_month"] == "2024-03"]["pred_rate_rf"].to_numpy()
    mar_fut = oos_future[oos_future["fold_month"] == "2024-03"]["pred_rate_rf"].to_numpy()
    assert np.allclose(mar_orig, mar_fut, atol=1e-12)


def test_parse_total_games_and_metrics():
    assert parse_total_games_from_score("6-4 7-6(5)") == 23.0
    assert parse_total_games_from_score("7-6(3) 6-7(6) 6-4") == 36.0
    metrics = compute_regression_metrics(pd.Series([10.0, 6.0]), pd.Series([11.0, 5.0]))
    assert metrics["n"] == 2
    assert np.isclose(metrics["mae"], 1.0)
    assert np.isclose(metrics["bias"], 0.0)
