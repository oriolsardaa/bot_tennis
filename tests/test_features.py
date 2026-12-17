"""Strict anti-leakage, t+1 inference state, retirement filtering, and hierarchical prior tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import build_causal_features, fit_height_median, impute_heights


def _make_match(
    match_num: int,
    tourney_date: int,
    winner: str,
    loser: str,
    w_ace: float,
    w_svpt: float,
    l_ace: float,
    l_svpt: float,
    surface: str = "Hard",
    indoor: int = 0,
    score: str = "6-4 6-4",
    tourney_id: str = "2025-100",
    round_str: str = "R32",
    round_rank: int = 8,
    w_ht: float = 190.0,
    l_ht: float = 185.0,
) -> dict:
    return {
        "match_id": f"{tourney_id}_{match_num}",
        "Date": pd.to_datetime(str(tourney_date), format="%Y%m%d"),
        "tourney_id": tourney_id,
        "tourney_name": "Test Open",
        "round": round_str,
        "round_rank": round_rank,
        "match_num": match_num,
        "Surface": surface,
        "Indoor": indoor,
        "Indoor_Code": "I" if indoor == 1 else "O",
        "Surface_Type": f"{surface}_{'I' if indoor == 1 else 'O'}",
        "best_of": 3,
        "score": score,
        "winner_name": winner,
        "loser_name": loser,
        "winner_ht": w_ht,
        "loser_ht": l_ht,
        "winner_hand_clean": "R",
        "loser_hand_clean": "L",
        "w_ace": w_ace,
        "w_svpt": w_svpt,
        "l_ace": l_ace,
        "l_svpt": l_svpt,
        "w_SvGms": 10.0,
        "l_SvGms": 10.0,
        "is_retirement": "RET" in score,
        "is_walkover_or_def": ("W/O" in score) or ("DEF" in score),
    }


def test_anti_leakage_future_matches_do_not_alter_past_features():
    base_matches = pd.DataFrame(
        [
            _make_match(1, 20250101, "Player A", "Player B", 10, 50, 4, 50),
            _make_match(2, 20250110, "Player A", "Player C", 12, 60, 3, 60),
            _make_match(3, 20250120, "Player B", "Player C", 8, 80, 6, 80),
        ]
    )

    future_modified = pd.concat(
        [
            base_matches,
            pd.DataFrame(
                [
                    _make_match(4, 20250201, "Player A", "Player B", 40, 100, 35, 100, tourney_id="2025-200"),
                    _make_match(5, 20250215, "Player C", "Player A", 50, 120, 45, 120, tourney_id="2025-300"),
                ]
            ),
        ],
        ignore_index=True,
    )

    res_base = build_causal_features(base_matches).df_features
    res_future = build_causal_features(future_modified).df_features

    # Restrict to the original 3 matches
    sub_future = res_future[res_future["match_id"].isin(res_base["match_id"])].reset_index(drop=True)
    cols_to_check = [
        "P_Ace_Rate_15",
        "P_Ace_Rate_5",
        "P_Allowed_Rate_15",
        "Opp_Allowed_15",
        "Proj_Ace_15",
        "Proj_Ace_5",
        "P_Svpt_15",
        "P_Svpt_5",
        "days_since_last_match_on_surface",
    ]
    for col in cols_to_check:
        assert np.allclose(
            res_base[col].fillna(-999.0),
            sub_future[col].fillna(-999.0),
            atol=1e-12,
        ), f"Leakage detected in column {col}"


def test_first_match_does_not_leak_own_target_and_last_match_updates_inference_state():
    m1 = _make_match(1, 20250101, "Alpha", "Beta", w_ace=20, w_svpt=100, l_ace=2, l_svpt=100)
    m2 = _make_match(2, 20250115, "Alpha", "Gamma", w_ace=5, w_svpt=50, l_ace=5, l_svpt=50)
    df = pd.DataFrame([m1, m2])

    result = build_causal_features(df)
    feats = result.df_features

    # First match for Alpha must NOT use Alpha's own 0.20 Ace_Rate
    alpha_m1 = feats[(feats["match_id"] == "2025-100_1") & (feats["Player"] == "Alpha")].iloc[0]
    assert abs(alpha_m1["P_Ace_Rate_15"] - 0.20) > 1e-6

    # Second match for Alpha has pre-match feature equal to m1's 0.20
    alpha_m2 = feats[(feats["match_id"] == "2025-100_2") & (feats["Player"] == "Alpha")].iloc[0]
    assert np.isclose(alpha_m2["P_Ace_Rate_15"], 0.20)

    # Inference state t+1 MUST include m2 (0.10 Ace_Rate), NOT stay stuck at m1 (0.20)!
    state_alpha = result.inference_state["surface_type_stats"]["Alpha||Hard_O"]
    alpha_val = 2.0 / (15 + 1)
    expected_ema15 = (0.10 + (1 - alpha_val) * 0.20) / (1.0 + (1 - alpha_val))
    assert np.isclose(state_alpha["ace_15"], expected_ema15, atol=1e-12)
    assert state_alpha["last_match_date"] == "2025-01-15"


def test_retirements_excluded_from_svpt_ema_and_short_matches_excluded_from_ace_ema():
    matches = pd.DataFrame(
        [
            # Normal match: Alpha serves 80 pts, 8 aces (0.10)
            _make_match(1, 20250101, "Alpha", "Beta", w_ace=8, w_svpt=80, l_ace=4, l_svpt=80),
            # Short RET match (<20 svpt): Alpha serves 10 pts, 5 aces (0.50) -> excluded from BOTH Ace & Svpt EMAs!
            _make_match(2, 20250110, "Alpha", "Gamma", w_ace=5, w_svpt=10, l_ace=0, l_svpt=10, score="2-0 RET"),
            # Longer RET match (>=20 svpt): Alpha serves 40 pts, 8 aces (0.20) -> updates Ace EMA, NOT Svpt EMA!
            _make_match(3, 20250120, "Alpha", "Delta", w_ace=8, w_svpt=40, l_ace=2, l_svpt=40, score="6-4 1-0 RET"),
        ]
    )

    result = build_causal_features(matches)
    feats = result.df_features
    alpha_m3 = feats[(feats["match_id"] == "2025-100_3") & (feats["Player"] == "Alpha")].iloc[0]

    # Before m3, m2 (<20 svpt, RET) was ignored -> P_Ace_Rate_15 == 0.10 and P_Svpt_15 == 80.0
    assert np.isclose(alpha_m3["P_Ace_Rate_15"], 0.10)
    assert np.isclose(alpha_m3["P_Svpt_15"], 80.0)
    assert bool(alpha_m3["is_retirement"]) is True

    # After m3 (>=20 svpt, RET), Ace_Rate updates with 0.20, while Svpt_15 STILL remains 80.0!
    state_alpha = result.inference_state["surface_type_stats"]["Alpha||Hard_O"]
    assert state_alpha["ace_15"] > 0.10
    assert np.isclose(state_alpha["svpt_15"], 80.0)


def test_hierarchical_fallback_for_rare_clay_indoor():
    # Clay_O matches build player's Clay history; debut in Clay_I falls back to (Player, Clay)
    matches = pd.DataFrame(
        [
            _make_match(1, 20250101, "ClaySpecialist", "Opp1", w_ace=12, w_svpt=80, l_ace=2, l_svpt=80, surface="Clay", indoor=0),
            _make_match(2, 20250201, "ClaySpecialist", "Opp2", w_ace=6, w_svpt=60, l_ace=3, l_svpt=60, surface="Clay", indoor=1),
        ]
    )
    feats = build_causal_features(matches).df_features
    debut_clay_i = feats[(feats["match_id"] == "2025-100_2") & (feats["Player"] == "ClaySpecialist")].iloc[0]

    assert debut_clay_i["P_Ace_Source"] == "player_surface"
    assert np.isclose(debut_clay_i["P_Ace_Rate_15"], 12.0 / 80.0)


def test_height_median_fitted_only_on_train():
    train_df = pd.DataFrame(
        [
            {"Player": "P1", "Player_Height": 180.0, "Opponent_Height": 182.0},
            {"Player": "P2", "Player_Height": 184.0, "Opponent_Height": 180.0},
        ]
    )
    test_df = pd.DataFrame(
        [
            {"Player": "P3", "Player_Height": 210.0, "Opponent_Height": np.nan},
        ]
    )
    median_train = fit_height_median(train_df)
    assert np.isclose(median_train, 182.0)

    test_imputed = impute_heights(test_df, median_train)
    assert np.isclose(test_imputed.loc[0, "Opponent_Height"], 182.0)
