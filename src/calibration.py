"""Calibrated Negative Binomial vs Poisson probability engine and walk-forward validation (Bloc 4B)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson
from sklearn.model_selection import GroupKFold

from src.backtest import generate_walk_forward_folds, parse_total_games_from_score
from src.config import (
    DATA_DIR,
    GAME_LENGTH_REL_STD_BO3,
    GAME_LENGTH_REL_STD_BO5,
    MIN_SVPT_FOR_EMA,
    MODEL_FEATURES_V3,
    REPORTS_DIR,
    XGB_MODEL_PARAMS,
)
from src.data_loader import load_raw_matches
from src.features import (
    apply_debut_prior,
    build_causal_features,
    fit_debut_prior_table,
    fit_height_median,
    fit_svpt_per_game_table,
    impute_heights,
    predict_svpt_per_game,
)

logger = logging.getLogger(__name__)


def fit_negbin_alpha(y_true: np.ndarray, mu_pred: np.ndarray) -> float:
    """Method-of-moments estimator for Negative Binomial overdispersion alpha >= 0.

    Var(Y | mu) = mu + alpha * mu^2, where r = 1 / alpha.
    """
    y = np.asarray(y_true, dtype=float)
    mu = np.clip(np.asarray(mu_pred, dtype=float), 0.1, None)
    denom = float(np.sum(mu ** 2))
    if denom <= 0.0:
        return 0.05
    excess = float(np.sum((y - mu) ** 2 - mu))
    alpha = max(0.005, excess / denom)
    return float(min(alpha, 1.5))


@dataclass
class OverdispersionCalibrator:
    """Stores hierarchical Negative Binomial overdispersion alpha by (Surface_Type, Best_of)."""

    alpha_by_st_bo: dict[str, float]
    alpha_by_st: dict[str, float]
    alpha_by_bo: dict[int, float]
    alpha_global: float
    game_rel_std_bo3: float = GAME_LENGTH_REL_STD_BO3
    game_rel_std_bo5: float = GAME_LENGTH_REL_STD_BO5

    @classmethod
    def fit_from_residuals(
        cls,
        y_true: np.ndarray,
        mu_pred: np.ndarray,
        surface_types: pd.Series,
        best_ofs: pd.Series,
        game_rel_std_bo3: float = GAME_LENGTH_REL_STD_BO3,
        game_rel_std_bo5: float = GAME_LENGTH_REL_STD_BO5,
    ) -> "OverdispersionCalibrator":
        df = pd.DataFrame(
            {
                "y": np.asarray(y_true, dtype=float),
                "mu": np.asarray(mu_pred, dtype=float),
                "st": surface_types.astype(str).to_numpy(),
                "bo": best_ofs.astype(int).to_numpy(),
            }
        )
        alpha_global = fit_negbin_alpha(df["y"].to_numpy(), df["mu"].to_numpy())
        alpha_by_bo = {
            int(bo): fit_negbin_alpha(sub["y"].to_numpy(), sub["mu"].to_numpy())
            for bo, sub in df.groupby("bo")
            if len(sub) >= 50
        }
        alpha_by_st = {
            str(st): fit_negbin_alpha(sub["y"].to_numpy(), sub["mu"].to_numpy())
            for st, sub in df.groupby("st")
            if len(sub) >= 50
        }
        alpha_by_st_bo = {
            f"{st}||{int(bo)}": fit_negbin_alpha(sub["y"].to_numpy(), sub["mu"].to_numpy())
            for (st, bo), sub in df.groupby(["st", "bo"])
            if len(sub) >= 50
        }
        return cls(
            alpha_by_st_bo=alpha_by_st_bo,
            alpha_by_st=alpha_by_st,
            alpha_by_bo=alpha_by_bo,
            alpha_global=alpha_global,
            game_rel_std_bo3=game_rel_std_bo3,
            game_rel_std_bo5=game_rel_std_bo5,
        )

    def get_alpha(self, surface_type: str, best_of: int) -> float:
        key = f"{surface_type}||{int(best_of)}"
        if key in self.alpha_by_st_bo:
            return float(self.alpha_by_st_bo[key])
        if surface_type in self.alpha_by_st:
            return float(self.alpha_by_st[surface_type])
        if int(best_of) in self.alpha_by_bo:
            return float(self.alpha_by_bo[int(best_of)])
        return float(self.alpha_global)

    def get_game_rel_std(self, best_of: int) -> float:
        return self.game_rel_std_bo5 if int(best_of) == 5 else self.game_rel_std_bo3


def negbin_prob_over_under(mu: float, alpha: float, line: float) -> tuple[float, float]:
    """Exact discrete Negative Binomial P(X > line) and P(X < line)."""
    mu_safe = max(float(mu), 1e-4)
    if alpha <= 1e-6:
        p_le = float(poisson.cdf(np.floor(line), mu_safe))
        p_lt = float(poisson.cdf(np.ceil(line) - 1.0, mu_safe))
        return 1.0 - p_le, p_lt

    r = 1.0 / float(alpha)
    p = r / (r + mu_safe)
    # For X > line: if line is 8.5, floor(8.5)=8 -> 1 - P(X <= 8)
    # For X < line: if line is 8.5, ceil(8.5)-1=8 -> P(X <= 8); if line is 8.0 -> P(X <= 7)
    p_over = 1.0 - float(nbinom.cdf(np.floor(line), r, p))
    p_under = float(nbinom.cdf(np.ceil(line) - 1.0, r, p))
    return float(np.clip(p_over, 0.0, 1.0)), float(np.clip(p_under, 0.0, 1.0))


def simulate_match_aces(
    mu_p1: float,
    mu_p2: float,
    alpha: float,
    best_of: int,
    game_rel_std: float = 0.0,
    n_sims: int = 20_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Vectorized Monte Carlo simulation sharing match-length uncertainty across both players."""
    rng = np.random.default_rng(seed)
    mu1 = max(float(mu_p1), 1e-4)
    mu2 = max(float(mu_p2), 1e-4)

    if game_rel_std > 0:
        # Gamma distribution with mean=1.0 and std=game_rel_std
        k_g = 1.0 / (float(game_rel_std) ** 2)
        length_factor = np.clip(rng.gamma(shape=k_g, scale=1.0 / k_g, size=n_sims), 0.45, 2.2)
    else:
        length_factor = np.ones(n_sims, dtype=float)

    mu1_draws = mu1 * length_factor
    mu2_draws = mu2 * length_factor

    if alpha <= 1e-6:
        x1 = rng.poisson(mu1_draws)
        x2 = rng.poisson(mu2_draws)
    else:
        # Gamma-Poisson mixture equals exact Negative Binomial(r, r/(r+mu))
        r = 1.0 / float(alpha)
        lam1 = rng.gamma(shape=r, scale=mu1_draws / r)
        lam2 = rng.gamma(shape=r, scale=mu2_draws / r)
        x1 = rng.poisson(lam1)
        x2 = rng.poisson(lam2)

    xtot = x1 + x2

    def _quantiles(arr: np.ndarray) -> dict[str, float]:
        q10, q25, q50, q75, q90 = np.percentile(arr, [10, 25, 50, 75, 90])
        return {
            "p10": float(q10),
            "p25": float(q25),
            "p50": float(q50),
            "p75": float(q75),
            "p90": float(q90),
        }

    p1_gt = float(np.mean(x1 > x2))
    tie = float(np.mean(x1 == x2))
    p2_gt = float(np.mean(x2 > x1))

    return {
        "x1": x1,
        "x2": x2,
        "xtot": xtot,
        "p1_quantiles": _quantiles(x1),
        "p2_quantiles": _quantiles(x2),
        "total_quantiles": _quantiles(xtot),
        "prob_p1_gt_p2": p1_gt,
        "prob_tie": tie,
        "prob_p2_gt_p1": p2_gt,
    }


def line_probs_from_samples(samples: np.ndarray, line: float) -> tuple[float, float, float]:
    """Return (P(X > line), P(X < line), P(X == line)) from integer Monte Carlo draws."""
    p_over = float(np.mean(samples > line))
    p_under = float(np.mean(samples < line))
    p_push = float(np.mean(samples == line))
    return p_over, p_under, p_push


def _brier_and_logloss(y_bin: np.ndarray, p_pred: np.ndarray) -> tuple[float, float]:
    p = np.clip(p_pred, 1e-6, 1.0 - 1e-6)
    brier = float(np.mean((y_bin - p) ** 2))
    logloss = float(-np.mean(y_bin * np.log(p) + (1.0 - y_bin) * np.log(1.0 - p)))
    return brier, logloss


def evaluate_walk_forward_calibration(
    output_path: Path | str = REPORTS_DIR / "v3_calibration.md",
) -> dict[str, Any]:
    """Evaluate Poisson vs NegBin vs NegBin+GameUncertainty calibration on 34 walk-forward folds."""
    from xgboost import XGBRegressor

    df_matches = load_raw_matches(DATA_DIR)
    ordered = df_matches.sort_values(
        by=["Date", "tourney_id", "round_rank", "match_num", "match_id"],
        kind="mergesort",
    ).reset_index(drop=True)
    ordered["total_games"] = ordered["score"].map(parse_total_games_from_score)
    ordered["total_games"] = ordered["total_games"].fillna(ordered["w_SvGms"] + ordered["l_SvGms"])

    df_causal = build_causal_features(ordered).df_features
    folds = generate_walk_forward_folds(ordered, min_train_months=12)

    records: list[dict[str, Any]] = []
    match_records: list[dict[str, Any]] = []

    for fold_idx, fold in enumerate(folds):
        train_set = set(fold.train_match_ids)
        test_set = set(fold.test_match_ids)

        train_valid = df_causal[
            df_causal["match_id"].isin(train_set)
            & (~df_causal["is_walkover_or_def"])
            & (df_causal["Svpt_Made"] >= MIN_SVPT_FOR_EMA)
        ].copy()
        test_rows = df_causal[df_causal["match_id"].isin(test_set)].copy()

        h_med = fit_height_median(train_valid)
        train_valid = impute_heights(train_valid, h_med)
        test_rows = impute_heights(test_rows, h_med)

        deb_table = fit_debut_prior_table(train_valid)
        train_valid = apply_debut_prior(train_valid, deb_table)
        test_rows = apply_debut_prior(test_rows, deb_table)

        svpt_table = fit_svpt_per_game_table(train_valid)

        # Out-of-fold predictions inside train_valid (grouped by match_id) to calibrate alpha without overfitting
        gkf = GroupKFold(n_splits=3)
        oof_rates = np.zeros(len(train_valid), dtype=float)
        for tr_i, va_i in gkf.split(train_valid, groups=train_valid["match_id"]):
            m_cv = XGBRegressor(**XGB_MODEL_PARAMS)
            m_cv.fit(train_valid.iloc[tr_i][MODEL_FEATURES_V3], train_valid.iloc[tr_i]["Ace_Rate"])
            oof_rates[va_i] = np.clip(m_cv.predict(train_valid.iloc[va_i][MODEL_FEATURES_V3]), 0.0, 1.0)

        train_comp_mask = (~train_valid["is_incomplete"]).to_numpy()
        tr_comp = train_valid.loc[train_comp_mask]
        oof_rates_comp = oof_rates[train_comp_mask]
        tr_est_svpt = np.array(
            [
                (tg / 2.0) * predict_svpt_per_game(svpt_table, st, sf, bo, r)
                for tg, st, sf, bo, r in zip(
                    tr_comp["total_games"],
                    tr_comp["Surface_Type"],
                    tr_comp["Surface"],
                    tr_comp["Best_of"],
                    oof_rates_comp,
                )
            ]
        )
        tr_mu_aces = oof_rates_comp * tr_est_svpt

        # Fit alpha cleanly on OOF residuals (for known total_games -> svpt variance)
        cal_known_games = OverdispersionCalibrator.fit_from_residuals(
            y_true=tr_comp["Aces_Made"].to_numpy(),
            mu_pred=tr_mu_aces,
            surface_types=tr_comp["Surface_Type"],
            best_ofs=tr_comp["Best_of"],
        )

        # Fit full fold model
        model = XGBRegressor(**XGB_MODEL_PARAMS)
        model.fit(train_valid[MODEL_FEATURES_V3], train_valid["Ace_Rate"])
        test_rates = np.clip(model.predict(test_rows[MODEL_FEATURES_V3]), 0.0, 1.0)
        test_rows["pred_rate"] = test_rates

        # Evaluate complete test rows
        test_comp = test_rows[~test_rows["is_incomplete"]].copy()
        for r in test_comp.itertuples(index=False):
            svpt_pg = predict_svpt_per_game(svpt_table, r.Surface_Type, r.Surface, r.Best_of, r.pred_rate)
            mu = float(r.pred_rate) * (float(r.total_games) / 2.0) * svpt_pg
            alpha = cal_known_games.get_alpha(str(r.Surface_Type), int(r.Best_of))
            game_std = cal_known_games.get_game_rel_std(int(r.Best_of))
            sim_unc = simulate_match_aces(
                mu, mu, alpha, int(r.Best_of), game_rel_std=game_std, n_sims=2000, seed=42 + fold_idx
            )

            # Synthetic lines around prediction: floor(mu)+0.5, max(0.5, floor(mu)-1.5), floor(mu)+2.5
            center_line = np.floor(mu) + 0.5
            low_line = max(0.5, np.floor(mu) - 1.5)
            high_line = np.floor(mu) + 2.5

            for line_kind, line_val in (("center", center_line), ("low", low_line), ("high", high_line)):
                y_over = 1.0 if float(r.Aces_Made) > line_val else 0.0
                p_pois_over = 1.0 - float(poisson.cdf(np.floor(line_val), max(mu, 1e-4)))
                p_nb_over, _ = negbin_prob_over_under(mu, alpha, line_val)
                p_sim_over, _, _ = line_probs_from_samples(sim_unc["x1"], line_val)

                records.append(
                    {
                        "line_kind": line_kind,
                        "line_val": line_val,
                        "mu": mu,
                        "y_over": y_over,
                        "p_poisson": p_pois_over,
                        "p_negbin": p_nb_over,
                        "p_negbin_unc": p_sim_over,
                        "alpha": alpha,
                    }
                )

        # Match-level H2H & Global total calibration (two rows per match_id)
        for mid, grp in test_comp.groupby("match_id"):
            if len(grp) != 2:
                continue
            r1 = grp.iloc[0]
            r2 = grp.iloc[1]
            pg1 = predict_svpt_per_game(svpt_table, str(r1["Surface_Type"]), str(r1["Surface"]), int(r1["Best_of"]), float(r1["pred_rate"]))
            pg2 = predict_svpt_per_game(svpt_table, str(r2["Surface_Type"]), str(r2["Surface"]), int(r2["Best_of"]), float(r2["pred_rate"]))
            mu1 = float(r1["pred_rate"]) * (float(r1["total_games"]) / 2.0) * pg1
            mu2 = float(r2["pred_rate"]) * (float(r2["total_games"]) / 2.0) * pg2
            alpha = cal_known_games.get_alpha(str(r1["Surface_Type"]), int(r1["Best_of"]))
            game_std = cal_known_games.get_game_rel_std(int(r1["Best_of"]))

            sim_nb = simulate_match_aces(mu1, mu2, alpha, int(r1["Best_of"]), game_rel_std=0.0, n_sims=2000, seed=100 + fold_idx)
            sim_nb_unc = simulate_match_aces(mu1, mu2, alpha, int(r1["Best_of"]), game_rel_std=game_std, n_sims=2000, seed=100 + fold_idx)
            sim_pois = simulate_match_aces(mu1, mu2, 0.0, int(r1["Best_of"]), game_rel_std=0.0, n_sims=2000, seed=100 + fold_idx)

            tot_line = np.floor(mu1 + mu2) + 0.5
            y_tot_over = 1.0 if (float(r1["Aces_Made"]) + float(r2["Aces_Made"])) > tot_line else 0.0
            p_tot_nb, _, _ = line_probs_from_samples(sim_nb["xtot"], tot_line)
            p_tot_nb_unc, _, _ = line_probs_from_samples(sim_nb_unc["xtot"], tot_line)
            p_tot_pois, _, _ = line_probs_from_samples(sim_pois["xtot"], tot_line)

            # Conditional on non-tie for 2-way H2H
            non_tie_real = float(r1["Aces_Made"]) != float(r2["Aces_Made"])
            p1_win_cond_nb = sim_nb["prob_p1_gt_p2"] / max(1.0 - sim_nb["prob_tie"], 1e-6)
            p1_win_cond_nb_unc = sim_nb_unc["prob_p1_gt_p2"] / max(1.0 - sim_nb_unc["prob_tie"], 1e-6)
            p1_win_cond_pois = sim_pois["prob_p1_gt_p2"] / max(1.0 - sim_pois["prob_tie"], 1e-6)

            match_records.append(
                {
                    "y_tot_over": y_tot_over,
                    "p_tot_nb": p_tot_nb,
                    "p_tot_nb_unc": p_tot_nb_unc,
                    "p_tot_pois": p_tot_pois,
                    "non_tie": non_tie_real,
                    "y_p1_win": 1.0 if float(r1["Aces_Made"]) > float(r2["Aces_Made"]) else 0.0,
                    "p_h2h_nb": p1_win_cond_nb,
                    "p_h2h_nb_unc": p1_win_cond_nb_unc,
                    "p_h2h_pois": p1_win_cond_pois,
                }
            )

    df_cal = pd.DataFrame(records)
    df_mcal = pd.DataFrame(match_records)

    # Calibration curve on center lines for NegBin vs Poisson
    df_center = df_cal[df_cal["line_kind"] == "center"].copy()
    lines: list[str] = [
        "# Bloc 4B — Calibració de Probabilitats (Poisson vs Binomial Negativa)",
        "",
        "Avaluació *out-of-sample* sobre els **34 *folds* walk-forward** de `XGBRegressor` (V3) amb dispersió `alpha` ajustada estrictament per CV interna dins del conjunt `train` de cada *fold*.",
        "",
        f"- **Mostra individual avaluada:** {len(df_center)} files × 3 línies sintètiques (`center`, `low`, `high`) = {len(df_cal)} avaluacions.",
        f"- **Mostra global / H2H:** {len(df_mcal)} partits complets.",
        f"- **Dispersió mitjana `alpha` NegBin:** `{df_cal['alpha'].mean():.4f}` (`r = 1/alpha ≈ {1.0 / df_cal['alpha'].mean():.1f}`).",
        "",
        "## 1. Brier Score i Log-Loss (menor = millor calibració)",
        "",
        "| Mercat / Línia | Poisson Brier | NegBin Brier | Poisson Log-Loss | NegBin Log-Loss | NegBin+GameUnc Brier |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for lk, lbl in (
        ("center", "Individual `floor(mu)+0.5`"),
        ("low", "Individual `mu - 2`"),
        ("high", "Individual `mu + 2`"),
        ("all", "**Individual (totes 3 línies)**"),
    ):
        sub = df_cal if lk == "all" else df_cal[df_cal["line_kind"] == lk]
        bp, lp = _brier_and_logloss(sub["y_over"].to_numpy(), sub["p_poisson"].to_numpy())
        bn, ln = _brier_and_logloss(sub["y_over"].to_numpy(), sub["p_negbin"].to_numpy())
        bu, _ = _brier_and_logloss(sub["y_over"].to_numpy(), sub["p_negbin_unc"].to_numpy())
        lines.append(f"| {lbl} | {bp:.5f} | **{bn:.5f}** | {lp:.5f} | **{ln:.5f}** | {bu:.5f} |")

    bp_t, lp_t = _brier_and_logloss(df_mcal["y_tot_over"].to_numpy(), df_mcal["p_tot_pois"].to_numpy())
    bn_t, ln_t = _brier_and_logloss(df_mcal["y_tot_over"].to_numpy(), df_mcal["p_tot_nb"].to_numpy())
    bu_t, _ = _brier_and_logloss(df_mcal["y_tot_over"].to_numpy(), df_mcal["p_tot_nb_unc"].to_numpy())
    lines.append(f"| Global Total `floor(mu1+mu2)+0.5` | {bp_t:.5f} | **{bn_t:.5f}** | {lp_t:.5f} | **{ln_t:.5f}** | {bu_t:.5f} |")

    m_nt = df_mcal[df_mcal["non_tie"]]
    bp_h, lp_h = _brier_and_logloss(m_nt["y_p1_win"].to_numpy(), m_nt["p_h2h_pois"].to_numpy())
    bn_h, ln_h = _brier_and_logloss(m_nt["y_p1_win"].to_numpy(), m_nt["p_h2h_nb"].to_numpy())
    bu_h, _ = _brier_and_logloss(m_nt["y_p1_win"].to_numpy(), m_nt["p_h2h_nb_unc"].to_numpy())
    lines.append(f"| H2H 2-way `P(J1 > J2)` | {bp_h:.5f} | **{bn_h:.5f}** | {lp_h:.5f} | **{ln_h:.5f}** | {bu_h:.5f} |")

    lines.extend(
        [
            "",
            "## 2. Corba de calibració real vs predita (totes les línies individuals)",
            "",
            "| Tram `P_pred` | N | `P_pred` Mitjana | Freqüència Real (`NegBin`) | Freqüència Real (`Poisson`) |",
            "|---|---:|---:|---:|---:|",
        ]
    )

    bins = [0.0, 0.2, 0.35, 0.45, 0.55, 0.65, 0.8, 1.01]
    labels = ["0.00–0.20", "0.20–0.35", "0.35–0.45", "0.45–0.55", "0.55–0.65", "0.65–0.80", "0.80–1.00"]
    df_cal["bin_nb"] = pd.cut(df_cal["p_negbin"], bins=bins, labels=labels, right=False)
    df_cal["bin_po"] = pd.cut(df_cal["p_poisson"], bins=bins, labels=labels, right=False)

    for lbl in labels:
        s_nb = df_cal[df_cal["bin_nb"] == lbl]
        s_po = df_cal[df_cal["bin_po"] == lbl]
        if len(s_nb) == 0:
            continue
        p_m = s_nb["p_negbin"].mean()
        y_nb = s_nb["y_over"].mean()
        y_po = s_po["y_over"].mean() if len(s_po) > 0 else float("nan")
        lines.append(f"| {lbl} | {len(s_nb)} | {p_m:.3f} | **{y_nb:.3f}** | {y_po:.3f} |")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "n_eval": len(df_cal),
        "n_matches": len(df_mcal),
        "alpha_mean": float(df_cal["alpha"].mean()),
        "brier_poisson": _brier_and_logloss(df_cal["y_over"].to_numpy(), df_cal["p_poisson"].to_numpy())[0],
        "brier_negbin": _brier_and_logloss(df_cal["y_over"].to_numpy(), df_cal["p_negbin"].to_numpy())[0],
        "brier_negbin_unc": _brier_and_logloss(df_cal["y_over"].to_numpy(), df_cal["p_negbin_unc"].to_numpy())[0],
        "logloss_poisson": _brier_and_logloss(df_cal["y_over"].to_numpy(), df_cal["p_poisson"].to_numpy())[1],
        "logloss_negbin": _brier_and_logloss(df_cal["y_over"].to_numpy(), df_cal["p_negbin"].to_numpy())[1],
        "logloss_negbin_unc": _brier_and_logloss(df_cal["y_over"].to_numpy(), df_cal["p_negbin_unc"].to_numpy())[1],
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    res = evaluate_walk_forward_calibration()
    print("Calibration summary:", res)
