"""Tests for data loading, schema validation, deduplication, and chronological ordering."""

from __future__ import annotations

import pandas as pd

from src.config import DATA_DIR
from src.data_loader import expand_to_player_rows, load_raw_matches


def test_real_dataset_no_nat_and_strict_order():
    df_matches = load_raw_matches(DATA_DIR)
    assert not df_matches.empty

    # 1. Zero NaT in Date
    assert df_matches["Date"].isna().sum() == 0
    assert pd.api.types.is_datetime64_any_dtype(df_matches["Date"])

    # 2. Unique match_id and zero duplicates
    assert df_matches["match_id"].is_unique

    # 3. No missing Surface or Indoor_Code after cleaning
    assert df_matches["Surface"].isna().sum() == 0
    assert df_matches["Indoor_Code"].isna().sum() == 0
    assert set(df_matches["Indoor_Code"].unique()).issubset({"I", "O"})

    # 4. Stockholm 2026-429 explicit indoor override (not silently marked Outdoor)
    stockholm = df_matches[df_matches["tourney_id"] == "2026-429"]
    assert not stockholm.empty
    assert (stockholm["Indoor_Code"] == "I").all()
    assert (stockholm["Indoor"] == 1).all()

    # 5. Strict chronological order: dates non-decreasing
    assert df_matches["Date"].is_monotonic_increasing

    # 6. Round hierarchy overrides reverse match_num (2024-7696 Next Gen Finals: RR before F)
    ng = df_matches[df_matches["tourney_id"] == "2024-7696"]
    rr_idx = ng[ng["round"] == "RR"].index.max()
    f_idx = ng[ng["round"] == "F"].index.min()
    assert rr_idx < f_idx

    # 7. Heights stay NaN when missing (not leaked globally before train/test split)
    assert df_matches["winner_ht"].isna().any() or df_matches["loser_ht"].isna().any()


def test_expand_to_player_rows_zero_duplicates():
    df_matches = load_raw_matches(DATA_DIR)
    df_players = expand_to_player_rows(df_matches)

    assert len(df_players) == 2 * len(df_matches)
    assert df_players["Date"].isna().sum() == 0
    assert df_players.duplicated(subset=["match_id", "Player"]).sum() == 0


def test_deduplication_overlapping_ongoing_tourneys(tmp_path):
    row_base = {
        "tourney_id": "2026-605",
        "tourney_name": "ATP Finals",
        "surface": "Hard",
        "tourney_level": "F",
        "indoor": "I",
        "tourney_date": 20261115,
        "match_num": 1,
        "best_of": 3,
        "round": "RR",
        "score": "6-4 6-4",
        "winner_name": "Jannik Sinner",
        "loser_name": "Taylor Fritz",
        "winner_ht": 191,
        "loser_ht": 196,
        "winner_hand": "R",
        "loser_hand": "R",
        "w_ace": 10,
        "w_svpt": 60,
        "l_ace": 8,
        "l_svpt": 62,
        "w_SvGms": 10,
        "l_SvGms": 10,
    }
    pd.DataFrame([row_base]).to_csv(tmp_path / "2026.csv", index=False)
    pd.DataFrame([row_base]).to_csv(tmp_path / "ongoing_tourneys.csv", index=False)

    df = load_raw_matches(data_dir=tmp_path, csv_files=("2026.csv", "ongoing_tourneys.csv"))
    assert len(df) == 1
    assert df.loc[0, "match_id"] == "2026-605_1"
