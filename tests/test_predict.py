"""Tests for prediction coherence, symmetry, fuzzy/accent matching, and missing history."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import build_causal_features, fit_height_median, impute_heights
from src.predict import (
    InvalidSurfaceError,
    OraclePredictor,
    PlayerNotFoundError,
    resolve_player_name,
)
from src.train import train_model_from_matches


def _build_synthetic_predictor() -> OraclePredictor:
    rows = []
    # Give Carlos Alcaraz, Jannik Sinner, Francisco Cerundolo, Juan Manuel Cerundolo, Daniel Merida matches
    # Note: Daniel Merida ONLY gets Clay_O and Hard_O matches (ZERO Hard_I matches!)
    specs = [
        (1, 20260110, "Carlos Alcaraz", "Francisco Cerundolo", 8, 70, 5, 70, "Hard", 0, 183, 185),
        (2, 20260210, "Jannik Sinner", "Carlos Alcaraz", 11, 75, 7, 75, "Hard", 1, 191, 183),
        (3, 20260310, "Jannik Sinner", "Juan Manuel Cerundolo", 12, 72, 3, 72, "Hard", 1, 191, 183),
        (4, 20260410, "Daniel Merida", "Francisco Cerundolo", 4, 68, 5, 68, "Clay", 0, 182, 185),
        (5, 20260810, "Daniel Merida", "Carlos Alcaraz", 5, 70, 8, 70, "Hard", 0, 182, 183),
    ]
    for mnum, dt, w, l, wa, ws, la, ls, surf, ind, wh, lh in specs:
        rows.append(
            {
                "match_id": f"2026-1_{mnum}",
                "Date": pd.to_datetime(str(dt), format="%Y%m%d"),
                "tourney_id": "2026-1",
                "tourney_name": "Synth",
                "round": "R32",
                "round_rank": 8,
                "match_num": mnum,
                "Surface": surf,
                "Indoor": ind,
                "Indoor_Code": "I" if ind == 1 else "O",
                "Surface_Type": f"{surf}_{'I' if ind == 1 else 'O'}",
                "best_of": 3,
                "score": "6-4 6-4",
                "winner_name": w,
                "loser_name": l,
                "winner_ht": float(wh),
                "loser_ht": float(lh),
                "winner_hand_clean": "R",
                "loser_hand_clean": "R",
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
    df_matches = pd.DataFrame(rows)
    artifact, _ = train_model_from_matches(df_matches, rf_params={"n_estimators": 20, "max_depth": 5, "random_state": 42})
    return OraclePredictor(artifact)


def test_prediction_coherence_realistic_aces_not_raw_rate():
    predictor = _build_synthetic_predictor()
    pred = predictor.predict_match(
        "Jannik Sinner",
        "Carlos Alcaraz",
        surface="Hard",
        indoor=1,
        best_of=3,
        total_games=22.5,
    )
    # Must multiply predicted rate by expected service points (~69.75), never raw rate ~0.1
    assert np.isclose(
        pred.player1.predicted_aces,
        pred.player1.predicted_ace_rate * pred.player1.expected_svpt,
    )
    assert pred.player1.predicted_aces > 1.0
    assert pred.player2.predicted_aces > 1.0
    assert np.isclose(pred.total_predicted_aces, pred.player1.predicted_aces + pred.player2.predicted_aces)


def test_prediction_symmetry_and_lowercase_surface():
    predictor = _build_synthetic_predictor()
    ab = predictor.predict_match("Jannik Sinner", "Carlos Alcaraz", surface="hard", indoor=1, best_of=3, total_games=22.5)
    ba = predictor.predict_match("Carlos Alcaraz", "Jannik Sinner", surface="HARD", indoor=1, best_of=3, total_games=22.5)

    assert ab.surface == "Hard"
    assert np.isclose(ab.player1.predicted_aces, ba.player2.predicted_aces, atol=1e-12)
    assert np.isclose(ab.player2.predicted_aces, ba.player1.predicted_aces, atol=1e-12)
    assert np.isclose(ab.player1.predicted_ace_rate, ba.player2.predicted_ace_rate, atol=1e-12)


def test_fuzzy_and_accent_resolution():
    players = [
        "Carlos Alcaraz",
        "Jannik Sinner",
        "Francisco Cerundolo",
        "Juan Manuel Cerundolo",
        "Daniel Merida",
    ]
    # Exact with accent
    assert resolve_player_name("Francisco Cerúndolo", players) == "Francisco Cerundolo"
    # Typo fuzzy match
    assert resolve_player_name("Jannik Sinerr", players) == "Jannik Sinner"
    # Unique surname
    assert resolve_player_name("Merida", players) == "Daniel Merida"
    # Ambiguous surname raises PlayerNotFoundError with both brothers suggested
    with pytest.raises(PlayerNotFoundError) as exc_info:
        resolve_player_name("Cerundolo", players)
    assert exc_info.value.ambiguous is True
    assert set(exc_info.value.suggestions) == {"Francisco Cerundolo", "Juan Manuel Cerundolo"}

    # Completely unknown player raises PlayerNotFoundError
    with pytest.raises(PlayerNotFoundError):
        resolve_player_name("Totally Unknown XYZ", players)


def test_player_without_surface_history_graceful_fallback_and_warning():
    predictor = _build_synthetic_predictor()
    pred = predictor.predict_match(
        "Daniel Merida",
        "Carlos Alcaraz",
        surface="Hard",
        indoor=1,
        best_of=3,
        total_games=21.5,
    )
    # Daniel Merida had 0 Hard_I matches in synthetic dataset -> graceful fallback to Hard
    assert pred.player1.surface_type_matches == 0
    assert pred.player1.ace_history_source == "player_surface"
    assert pred.player1.predicted_aces > 1.0
    assert any("Daniel Merida" in w and "Hard_I" in w for w in pred.warnings)


def test_invalid_surface_raises_clear_error():
    predictor = _build_synthetic_predictor()
    with pytest.raises(InvalidSurfaceError):
        predictor.predict_match("Jannik Sinner", "Carlos Alcaraz", surface="Carpet", indoor=0)
