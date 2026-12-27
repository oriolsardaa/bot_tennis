"""Unit tests for Negative Binomial calibration, Monte Carlo intervals, and +EV% betting rules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.betting_rules import (
    MarketLines,
    compute_ev_pct,
    compute_ev_stake_units,
    compute_implied_prob,
    evaluate_betting_opportunities,
    evaluate_h2h_market,
    evaluate_individual_market,
)
from src.calibration import (
    OverdispersionCalibrator,
    fit_negbin_alpha,
    line_probs_from_samples,
    negbin_prob_over_under,
    simulate_match_aces,
)
from src.config import DEFAULT_BETTING_CONFIG, MODEL_FEATURES_V3
from src.predict import OraclePredictor
from src.train import train_model_from_matches


def test_negbin_prob_over_under_and_poisson_limit():
    # Half-line probabilities must sum to 1 exactly
    p_over, p_under = negbin_prob_over_under(mu=7.5, alpha=0.09, line=7.5)
    assert 0.0 < p_over < 1.0
    assert 0.0 < p_under < 1.0
    assert np.isclose(p_over + p_under, 1.0, atol=1e-12)

    # Integer line leaves positive mass on exact tie (push)
    p_o_int, p_u_int = negbin_prob_over_under(mu=8.0, alpha=0.09, line=8.0)
    assert p_o_int + p_u_int < 1.0

    # Higher overdispersion widens tails (higher P(X > mu + 4))
    p_over_high_po, _ = negbin_prob_over_under(mu=7.0, alpha=0.0, line=11.5)
    p_over_high_nb, _ = negbin_prob_over_under(mu=7.0, alpha=0.20, line=11.5)
    assert p_over_high_nb > p_over_high_po

    # fit_negbin_alpha detects overdispersion when variance exceeds Poisson mean
    rng = np.random.default_rng(7)
    mu = np.full(4000, 8.0)
    r = 1.0 / 0.15
    y_nb = rng.poisson(rng.gamma(shape=r, scale=mu / r))
    alpha_hat = fit_negbin_alpha(y_nb, mu)
    assert 0.08 < alpha_hat < 0.25


def test_simulate_match_aces_quantiles_and_shared_length_correlation():
    sim_ind = simulate_match_aces(
        mu_p1=8.0, mu_p2=6.0, alpha=0.09, best_of=3, game_rel_std=0.0, n_sims=15_000, seed=1
    )
    sim_unc = simulate_match_aces(
        mu_p1=8.0, mu_p2=6.0, alpha=0.09, best_of=3, game_rel_std=0.16, n_sims=15_000, seed=1
    )

    assert np.isclose(sim_unc["prob_p1_gt_p2"] + sim_unc["prob_tie"] + sim_unc["prob_p2_gt_p1"], 1.0)
    assert sim_unc["prob_p1_gt_p2"] > sim_unc["prob_p2_gt_p1"]

    for q_key in ("p1_quantiles", "p2_quantiles", "total_quantiles"):
        q = sim_unc[q_key]
        assert q["p10"] <= q["p25"] <= q["p50"] <= q["p75"] <= q["p90"]

    # Shared TotalJocs uncertainty creates positive correlation between P1 and P2 aces
    corr_ind = float(np.corrcoef(sim_ind["x1"], sim_ind["x2"])[0, 1])
    corr_unc = float(np.corrcoef(sim_unc["x1"], sim_unc["x2"])[0, 1])
    assert abs(corr_ind) < 0.03
    assert corr_unc > 0.06
    assert corr_unc > corr_ind + 0.05

    # Total variance widens under game-length uncertainty
    assert np.var(sim_unc["xtot"]) > np.var(sim_ind["xtot"])

    p_o, p_u, p_p = line_probs_from_samples(sim_unc["x1"], 7.5)
    assert np.isclose(p_o + p_u + p_p, 1.0)
    assert np.isclose(p_p, 0.0)


def test_ev_math_and_conservative_kelly_sizing():
    assert np.isclose(compute_implied_prob(2.0), 0.5)
    assert np.isclose(compute_ev_pct(0.55, 2.0), 0.10)
    assert np.isclose(compute_ev_pct(0.50, 2.0), 0.0)

    # With push refund (e.g. H2H tie void or integer line)
    ev_push = compute_ev_pct(prob=0.50, odds=2.0, prob_push=0.10)
    assert np.isclose(ev_push, 0.10)

    with pytest.raises(ValueError):
        compute_ev_pct(0.5, 1.0)

    # Below minimum +EV threshold -> 0 stake
    assert compute_ev_stake_units(0.51, 2.0, ev_pct=0.02, config=DEFAULT_BETTING_CONFIG) == 0.0

    # Moderate +6% EV -> capped at 0.5U tier
    stake_low = compute_ev_stake_units(0.53, 2.0, ev_pct=0.06, config=DEFAULT_BETTING_CONFIG)
    assert 0.1 <= stake_low <= 0.5

    # Strong +12% EV -> capped at 1.0U tier
    stake_mid = compute_ev_stake_units(0.56, 2.0, ev_pct=0.12, config=DEFAULT_BETTING_CONFIG)
    assert 0.5 <= stake_mid <= 1.0

    # Longshot odds > 3.00 capped at max_longshot_stake_units (0.5U)
    stake_dog = compute_ev_stake_units(0.20, 6.0, ev_pct=0.20, config=DEFAULT_BETTING_CONFIG)
    assert 0.1 <= stake_dog <= DEFAULT_BETTING_CONFIG.max_longshot_stake_units


def test_ev_rules_blacklist_and_h2h_tie_refund():
    # +EV Under on blacklisted server must still be AVOID
    dec_bl = evaluate_individual_market(
        player_name="Alexander Zverev",
        predicted_aces=8.0,
        line=10.5,
        over_odds=2.40,
        under_odds=1.95,
        probs=(0.30, 0.70, 0.0),
    )
    assert dec_bl is not None
    assert dec_bl.action == "AVOID"
    assert dec_bl.blocked_by_blacklist is True
    assert dec_bl.ev_pct is not None and dec_bl.ev_pct > 0.30

    # Non-blacklisted player picks the positive EV Over
    dec_ov = evaluate_individual_market(
        player_name="Carlos Alcaraz",
        predicted_aces=9.5,
        line=7.5,
        over_odds=2.10,
        under_odds=1.80,
        probs=(0.60, 0.40, 0.0),
    )
    assert dec_ov is not None
    assert dec_ov.action == "BET"
    assert dec_ov.side == "OVER"
    assert np.isclose(dec_ov.ev_pct, 0.60 * 2.10 - 1.0)
    assert dec_ov.stake_units > 0.0

    # H2H +EV respects tie refund
    h2h = evaluate_h2h_market(
        p1_name="Jannik Sinner",
        pred_p1=9.0,
        odds_p1=2.10,
        p2_name="Carlos Alcaraz",
        pred_p2=7.0,
        odds_p2=1.85,
        prob_p1_gt_p2=0.55,
        prob_p2_gt_p1=0.35,
        prob_tie=0.10,
    )
    assert len(h2h) == 1
    assert h2h[0].selection.startswith("Jannik Sinner")
    assert h2h[0].market == "H2H +EV"
    assert np.isclose(h2h[0].ev_pct, 0.55 * (2.10 - 1.0) - 0.35)


def test_v3_xgb_predictor_outputs_intervals_probs_and_ev_decisions():
    rows = []
    specs = [
        (1, 20260110, "Carlos Alcaraz", "Francisco Cerundolo", 8, 70, 5, 70, "Hard", 0, 183, 185),
        (2, 20260210, "Jannik Sinner", "Carlos Alcaraz", 11, 75, 7, 75, "Hard", 1, 191, 183),
        (3, 20260310, "Jannik Sinner", "Alexander Zverev", 12, 72, 10, 72, "Hard", 1, 191, 198),
        (4, 20260410, "Alexander Zverev", "Carlos Alcaraz", 11, 74, 6, 74, "Hard", 1, 198, 183),
        (5, 20260510, "Jannik Sinner", "Francisco Cerundolo", 10, 68, 4, 68, "Clay", 0, 191, 185),
        (6, 20260610, "Alexander Zverev", "Francisco Cerundolo", 13, 76, 5, 76, "Hard", 0, 198, 185),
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
    artifact, meta = train_model_from_matches(
        pd.DataFrame(rows),
        model_params={"n_estimators": 20, "max_depth": 3, "learning_rate": 0.1, "min_child_weight": 1, "random_state": 42, "verbosity": 0},
    )
    assert meta["model_version"] == "oracle_v3_xgb"
    assert meta["features"] == MODEL_FEATURES_V3

    predictor = OraclePredictor(artifact)
    pred = predictor.predict_match("Jannik Sinner", "Alexander Zverev", surface="Hard", indoor=1, best_of=3, total_games=22.5, n_sims=5000)
    assert pred.player1.p25 is not None and pred.player1.p75 is not None
    assert pred.player1.p25 <= pred.player1.p50 <= pred.player1.p75
    assert pred.total_p25 is not None and pred.total_p75 is not None
    assert pred.prob_p1_gt_p2 is not None and pred.prob_p2_gt_p1 is not None
    assert np.isclose(pred.prob_p1_gt_p2 + pred.prob_p2_gt_p1 + float(pred.prob_tie), 1.0)

    lines = MarketLines(
        player1_line=3.5,
        player1_over_odds=1.95,
        player2_line=20.5,
        player2_under_odds=1.95,
        h2h_p1_odds=2.50,
    )
    ev = evaluate_betting_opportunities(pred, lines=lines)
    assert any(d.action == "AVOID" and d.blocked_by_blacklist for d in ev.decisions)
    assert any(d.action == "BET" and d.ev_pct is not None and d.ev_pct >= DEFAULT_BETTING_CONFIG.min_ev_pct for d in ev.decisions)
    assert len(ev.transition_warnings) >= 1


def test_overdispersion_calibrator_hierarchy():
    cal = OverdispersionCalibrator(
        alpha_by_st_bo={"Hard_I||3": 0.11},
        alpha_by_st={"Hard_I": 0.10},
        alpha_by_bo={3: 0.09},
        alpha_global=0.08,
    )
    assert cal.get_alpha("Hard_I", 3) == 0.11
    assert cal.get_alpha("Hard_I", 5) == 0.10
    assert cal.get_alpha("Clay_O", 3) == 0.09
    assert cal.get_alpha("Grass_O", 5) == 0.08
