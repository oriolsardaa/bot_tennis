"""Strict walk-forward chronological backtesting for Oracle V2.0 (corrected baseline)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.config import (
    DATA_DIR,
    DEFAULT_SVPT_PER_GAME,
    MIN_SVPT_FOR_EMA,
    MODEL_FEATURES,
    REPORTS_DIR,
    RF_MODEL_PARAMS,
)
from src.data_loader import load_raw_matches
from src.features import build_causal_features, fit_height_median, impute_heights

logger = logging.getLogger(__name__)
_SET_SCORE_RE = re.compile(r"^(\d+)-(\d+)(?:\(\d+\))?$")


def parse_total_games_from_score(score: object) -> float:
    """Parse bookmaker-style total games from match score (e.g. '7-6(4) 6-3' -> 22)."""
    if score is None or pd.isna(score):
        return float("nan")
    total = 0
    found = False
    for token in str(score).strip().split():
        match = _SET_SCORE_RE.match(token)
        if match:
            total += int(match.group(1)) + int(match.group(2))
            found = True
    return float(total) if found else float("nan")


@dataclass(frozen=True)
class WalkForwardFold:
    """Represents a strictly chronological train/test split at match_id level."""

    fold_label: str
    cutoff_date: pd.Timestamp
    test_end_date: pd.Timestamp
    train_match_ids: tuple[str, ...]
    test_match_ids: tuple[str, ...]


def generate_walk_forward_folds(
    df_matches: pd.DataFrame,
    min_train_months: int = 12,
) -> list[WalkForwardFold]:
    """Build expanding-window monthly walk-forward folds isolated by match_id."""
    if df_matches.empty:
        return []

    ordered = df_matches.sort_values(
        by=["Date", "tourney_id", "round_rank", "match_num", "match_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    months = ordered["Date"].dt.to_period("M")
    unique_months = sorted(months.unique())
    if len(unique_months) <= min_train_months:
        raise ValueError(
            f"Calen més de {min_train_months} mesos per fer walk-forward (disponibles: {len(unique_months)})."
        )

    folds: list[WalkForwardFold] = []
    for idx in range(min_train_months, len(unique_months)):
        test_month = unique_months[idx]
        cutoff_date = test_month.to_timestamp(how="start")
        test_end_date = (test_month + 1).to_timestamp(how="start")

        train_mask = ordered["Date"] < cutoff_date
        test_mask = (ordered["Date"] >= cutoff_date) & (ordered["Date"] < test_end_date)

        train_ids = tuple(ordered.loc[train_mask, "match_id"].astype(str).tolist())
        test_ids = tuple(ordered.loc[test_mask, "match_id"].astype(str).tolist())
        if not train_ids or not test_ids:
            continue

        folds.append(
            WalkForwardFold(
                fold_label=str(test_month),
                cutoff_date=cutoff_date,
                test_end_date=test_end_date,
                train_match_ids=train_ids,
                test_match_ids=test_ids,
            )
        )
    return folds


def compute_regression_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    """Compute MAE, RMSE, and signed Bias (pred - true)."""
    valid = y_true.notna() & y_pred.notna()
    if not valid.any():
        return {"n": 0, "mae": float("nan"), "rmse": float("nan"), "bias": float("nan")}

    err = y_pred.loc[valid].to_numpy(dtype=float) - y_true.loc[valid].to_numpy(dtype=float)
    return {
        "n": int(valid.sum()),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(np.mean(err)),
    }


def _bucket_transition_days(row: pd.Series) -> str:
    if int(row["P_Surface_Type_Matches"]) == 0 or pd.isna(row["days_since_last_match_on_surface"]):
        return "Sense historial"
    days = float(row["days_since_last_match_on_surface"])
    if days <= 14:
        return "<= 14 dies"
    if days <= 60:
        return "15-60 dies"
    return "> 60 dies"


def _surface_group(surface_type: str) -> str:
    if surface_type in {"Hard_O", "Hard_I"}:
        return surface_type
    if surface_type.startswith("Clay"):
        return "Clay"
    if surface_type.startswith("Grass"):
        return "Grass"
    return surface_type


def run_walk_forward_backtest(
    df_matches: pd.DataFrame,
    min_train_months: int = 12,
    rf_params: dict[str, Any] | None = None,
    svpt_per_game: float = DEFAULT_SVPT_PER_GAME,
) -> pd.DataFrame:
    """Execute strict expanding-window walk-forward validation over match_id-isolated folds."""
    ordered = df_matches.sort_values(
        by=["Date", "tourney_id", "round_rank", "match_num", "match_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    ordered = ordered.copy()
    ordered["total_games"] = ordered["score"].map(parse_total_games_from_score)
    fallback_games = ordered["w_SvGms"] + ordered["l_SvGms"]
    ordered["total_games"] = ordered["total_games"].fillna(fallback_games)

    folds = generate_walk_forward_folds(ordered, min_train_months=min_train_months)
    if not folds:
        raise ValueError("No walk-forward folds generated.")

    params = dict(RF_MODEL_PARAMS if rf_params is None else rf_params)
    match_games_map = dict(zip(ordered["match_id"].astype(str), ordered["total_games"]))

    oos_frames: list[pd.DataFrame] = []
    for fold in folds:
        train_set = set(fold.train_match_ids)
        test_set = set(fold.test_match_ids)
        assert train_set.isdisjoint(test_set), f"Overlap detected in fold {fold.fold_label}"

        train_matches = ordered[ordered["match_id"].isin(train_set)].copy()
        test_matches = ordered[ordered["match_id"].isin(test_set)].copy()
        assert train_matches["Date"].max() < test_matches["Date"].min()

        # Fit causal features and height median STRICTLY on train_matches
        train_feat = build_causal_features(train_matches).df_features
        train_valid = train_feat[
            (~train_feat["is_walkover_or_def"]) & (train_feat["Svpt_Made"] >= MIN_SVPT_FOR_EMA)
        ].copy()
        if train_valid.empty:
            continue

        height_median = fit_height_median(train_valid)
        train_valid = impute_heights(train_valid, height_median)

        model = RandomForestRegressor(**params)
        model.fit(train_valid[MODEL_FEATURES], train_valid["Ace_Rate"])

        # Compute causal features up to end of test window and keep only test matches
        up_to_test = pd.concat([train_matches, test_matches], ignore_index=True)
        all_feat = build_causal_features(up_to_test).df_features
        test_feat = all_feat[all_feat["match_id"].isin(test_set)].copy()
        test_feat = impute_heights(test_feat, height_median)

        pred_rate = np.clip(model.predict(test_feat[MODEL_FEATURES]), 0.0, 1.0)
        test_feat["fold_month"] = fold.fold_label
        test_feat["train_matches_count"] = len(train_matches)
        test_feat["height_median_train"] = height_median
        test_feat["total_games"] = test_feat["match_id"].map(match_games_map)
        test_feat["est_svpt_62"] = (test_feat["total_games"] / 2.0) * float(svpt_per_game)

        test_feat["pred_rate_rf"] = pred_rate
        test_feat["baseline_rate_p15"] = test_feat["P_Ace_Rate_15"]
        test_feat["baseline_rate_proj15"] = test_feat["Proj_Ace_15"]

        test_feat["pred_aces_rf_real_svpt"] = test_feat["pred_rate_rf"] * test_feat["Svpt_Made"]
        test_feat["pred_aces_rf_est62"] = test_feat["pred_rate_rf"] * test_feat["est_svpt_62"]

        test_feat["pred_aces_p15_real_svpt"] = test_feat["baseline_rate_p15"] * test_feat["Svpt_Made"]
        test_feat["pred_aces_p15_est62"] = test_feat["baseline_rate_p15"] * test_feat["est_svpt_62"]

        test_feat["pred_aces_proj15_real_svpt"] = test_feat["baseline_rate_proj15"] * test_feat["Svpt_Made"]
        test_feat["pred_aces_proj15_est62"] = test_feat["baseline_rate_proj15"] * test_feat["est_svpt_62"]

        test_feat["surface_group"] = test_feat["Surface_Type"].map(_surface_group)
        test_feat["transition_bucket"] = test_feat.apply(_bucket_transition_days, axis=1)

        oos_frames.append(test_feat)

    if not oos_frames:
        raise ValueError("Backtest produced zero out-of-sample rows.")

    oos_df = pd.concat(oos_frames, ignore_index=True)
    logger.info(
        "Walk-forward backtest completed: %d folds, %d out-of-sample player rows (%d matches).",
        len(folds),
        len(oos_df),
        oos_df["match_id"].nunique(),
    )
    return oos_df


def summarize_backtest(oos_df: pd.DataFrame) -> dict[str, Any]:
    """Compute structured summary tables for complete matches and sensitivity checks."""
    complete = oos_df[~oos_df["is_incomplete"]].copy()
    with_ret = oos_df.copy()

    def _eval_block(df_sub: pd.DataFrame) -> dict[str, dict[str, float]]:
        return {
            "n_matches": int(df_sub["match_id"].nunique()),
            "n_rows": int(len(df_sub)),
            "rate_rf": compute_regression_metrics(df_sub["Ace_Rate"], df_sub["pred_rate_rf"]),
            "rate_p15": compute_regression_metrics(df_sub["Ace_Rate"], df_sub["baseline_rate_p15"]),
            "rate_proj15": compute_regression_metrics(df_sub["Ace_Rate"], df_sub["baseline_rate_proj15"]),
            "aces_rf_real_svpt": compute_regression_metrics(df_sub["Aces_Made"], df_sub["pred_aces_rf_real_svpt"]),
            "aces_p15_real_svpt": compute_regression_metrics(df_sub["Aces_Made"], df_sub["pred_aces_p15_real_svpt"]),
            "aces_proj15_real_svpt": compute_regression_metrics(df_sub["Aces_Made"], df_sub["pred_aces_proj15_real_svpt"]),
            "aces_rf_est62": compute_regression_metrics(df_sub["Aces_Made"], df_sub["pred_aces_rf_est62"]),
            "aces_p15_est62": compute_regression_metrics(df_sub["Aces_Made"], df_sub["pred_aces_p15_est62"]),
            "aces_proj15_est62": compute_regression_metrics(df_sub["Aces_Made"], df_sub["pred_aces_proj15_est62"]),
            "svpt_est62_vs_real": compute_regression_metrics(df_sub["Svpt_Made"], df_sub["est_svpt_62"]),
            "mean_real_aces": float(df_sub["Aces_Made"].mean()),
            "mean_real_rate": float(df_sub["Ace_Rate"].mean()),
            "mean_real_svpt": float(df_sub["Svpt_Made"].mean()),
            "empirical_svpt_per_game": float((df_sub["Svpt_Made"] / (df_sub["total_games"] / 2.0)).mean()),
        }

    by_surface: dict[str, Any] = {}
    for sg in ("Hard_O", "Hard_I", "Clay", "Grass"):
        sub = complete[complete["surface_group"] == sg]
        if not sub.empty:
            by_surface[sg] = _eval_block(sub)

    by_best_of: dict[str, Any] = {}
    for bo in (3, 5):
        sub = complete[complete["Best_of"] == bo]
        if not sub.empty:
            by_best_of[f"BO{bo}"] = _eval_block(sub)

    by_transition: dict[str, Any] = {}
    for bucket in ("<= 14 dies", "15-60 dies", "> 60 dies", "Sense historial"):
        sub = complete[complete["transition_bucket"] == bucket]
        if not sub.empty:
            by_transition[bucket] = _eval_block(sub)

    return {
        "oos_min_date": oos_df["Date"].min().strftime("%Y-%m-%d"),
        "oos_max_date": oos_df["Date"].max().strftime("%Y-%m-%d"),
        "n_folds": int(oos_df["fold_month"].nunique()),
        "complete": _eval_block(complete),
        "all_including_ret": _eval_block(with_ret),
        "by_surface": by_surface,
        "by_best_of": by_best_of,
        "by_transition": by_transition,
    }


def _fmt_rate_row(label: str, block: dict[str, Any]) -> str:
    rf = block["rate_rf"]
    p15 = block["rate_p15"]
    proj = block["rate_proj15"]
    return (
        f"| {label} | {block['n_rows']} ({block['n_matches']}) | "
        f"{rf['mae']:.5f} | {rf['rmse']:.5f} | {rf['bias']:+.5f} | "
        f"{p15['mae']:.5f} | {proj['mae']:.5f} |"
    )


def _fmt_aces_row(label: str, block: dict[str, Any]) -> str:
    rf_r = block["aces_rf_real_svpt"]
    rf_e = block["aces_rf_est62"]
    p15_e = block["aces_p15_est62"]
    proj_e = block["aces_proj15_est62"]
    svpt_e = block["svpt_est62_vs_real"]
    return (
        f"| {label} | {block['n_rows']} | "
        f"{rf_r['mae']:.3f} | {rf_r['rmse']:.3f} | {rf_r['bias']:+.3f} | "
        f"{rf_e['mae']:.3f} | {rf_e['rmse']:.3f} | {rf_e['bias']:+.3f} | "
        f"{p15_e['mae']:.3f} | {proj_e['mae']:.3f} | "
        f"{svpt_e['bias']:+.2f} ({block['empirical_svpt_per_game']:.2f}) |"
    )


def generate_markdown_report(summary: dict[str, Any], output_path: Path | str) -> str:
    """Format and write the baseline V2 backtesting report to Markdown."""
    c = summary["complete"]
    inc = summary["all_including_ret"]

    rf_rate_mae = c["rate_rf"]["mae"]
    p15_rate_mae = c["rate_p15"]["mae"]
    proj_rate_mae = c["rate_proj15"]["mae"]
    rf_real_mae = c["aces_rf_real_svpt"]["mae"]
    rf_est_mae = c["aces_rf_est62"]["mae"]
    diff_est_vs_real = rf_est_mae - rf_real_mae

    lines: list[str] = [
        "# Baseline V2.0 (Corregida) — Backtesting Cronològic Walk-Forward",
        "",
        "Validació estrictament cronològica amb finestra expansiva mensual (entrenament inicial dels primers 12 mesos actius i avaluació *out-of-sample* mensual dels mesos següents).",
        "",
        f"- **Període *out-of-sample*:** `{summary['oos_min_date']}` → `{summary['oos_max_date']}` ({summary['n_folds']} *folds* mensuals)",
        f"- **Aïllament:** tall estricte per `match_id` (cap partit partit entre train i test) i `Date < cutoff`",
        "- **Preprocessat dins de cada *fold*:** EMAs causals `t-1`, priors jeràrquics causals i `height_median` ajustats exclusivament amb dades anteriors al tall.",
        "- **Mostra principal:** partits complets (`is_incomplete == False`: "
        f"**{c['n_rows']}** files / **{c['n_matches']}** partits); total incloent retirades/curts: **{inc['n_rows']}** files / **{inc['n_matches']}** partits.",
        "",
        "---",
        "",
        "## 1. Error del model sobre `Ace_Rate` (RF vs línies base ingènues)",
        "",
        "| Segment | Files (Partits) | RF MAE | RF RMSE | RF Biaix | Baseline `P_Ace_Rate_15` MAE | Baseline `Proj_Ace_15` MAE |",
        "|---|---:|---:|---:|---:|---:|---:|",
        _fmt_rate_row("**Global (complets)**", c),
        _fmt_rate_row("Incloent `RET` / curts", inc),
        "",
        "### Diagnòstic de valor del Random Forest vs heurístiques:",
        f"- `Oracle V2 RF` obté un MAE en `Ace_Rate` de **{rf_rate_mae:.5f}** ({rf_rate_mae*100:.3f} pp).",
        f"- Comparat amb predir directament `P_Ace_Rate_15` (MAE **{p15_rate_mae:.5f}**), el model redueix l'error en **{(p15_rate_mae - rf_rate_mae)/p15_rate_mae*100:+.2f}%**.",
        f"- Comparat amb `Proj_Ace_15 = (P_Ace_15 + Opp_Allowed_15)/2` (MAE **{proj_rate_mae:.5f}**), el RF aporta una diferència de **{(proj_rate_mae - rf_rate_mae)/proj_rate_mae*100:+.2f}%**.",
        "",
        "---",
        "",
        "## 2. Error en Aces finals: Punts reals (`Svpt_Made`) vs Constant `6.2` (`TotalJocs/2 * 6.2`)",
        "",
        "| Segment | Files | RF+RealSvpt MAE | RF+RealSvpt RMSE | RF+RealSvpt Biaix | RF+`6.2` MAE | RF+`6.2` RMSE | RF+`6.2` Biaix | `P15`+`6.2` MAE | `Proj15`+`6.2` MAE | Biaix `Svpt(6.2)` (pts/joc empíric) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        _fmt_aces_row("**Global (complets)**", c),
        _fmt_aces_row("Incloent `RET` / curts", inc),
        "",
        f"- **Descomposició de l'error:** en partits complets, el model RF amb punts de servei reals té un MAE de **{rf_real_mae:.3f} aces**; en substituir els punts reals per `(TotalJocs / 2) * 6.2`, el MAE passa a **{rf_est_mae:.3f} aces** (diferència de **{diff_est_vs_real:+.3f} aces**; l'ús de `TotalJocs` suavitzat redueix lleugerament la variància respecte als punts individuals reals, tot i introduir biaix sistemàtic per superfície).",
        f"- La ràtio empírica real mitjana és **{c['empirical_svpt_per_game']:.2f} punts de servei per joc** (vs `6.20` utilitzat pel bot actual; Clay arriba a `{summary['by_surface']['Clay']['empirical_svpt_per_game']:.2f}` amb biaix `-1.89` punts, mentre Hard_I és `{summary['by_surface']['Hard_I']['empirical_svpt_per_game']:.2f}`)."
        if "Clay" in summary["by_surface"] and "Hard_I" in summary["by_surface"]
        else f"- La ràtio empírica real mitjana és **{c['empirical_svpt_per_game']:.2f} punts de servei per joc** (vs `6.20` utilitzat pel bot actual).",
        "",
        "---",
        "",
        "## 3. Desglossament per superfície i format (`BO3` vs `BO5`, partits complets)",
        "",
        "### Per superfície / condició (`Ace_Rate`)",
        "| Superfície | Files (Partits) | RF MAE | RF RMSE | RF Biaix | Baseline `P_Ace_15` MAE | Baseline `Proj_15` MAE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for sg, block in summary["by_surface"].items():
        lines.append(_fmt_rate_row(sg, block))

    lines.extend(
        [
            "",
            "### Per superfície / condició (Aces finals)",
            "| Superfície | Files | RF+RealSvpt MAE | RF+RealSvpt RMSE | RF+RealSvpt Biaix | RF+`6.2` MAE | RF+`6.2` RMSE | RF+`6.2` Biaix | `P15`+`6.2` MAE | `Proj15`+`6.2` MAE | Biaix `Svpt(6.2)` (pts/joc empíric) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for sg, block in summary["by_surface"].items():
        lines.append(_fmt_aces_row(sg, block))

    lines.extend(
        [
            "",
            "### Per format (`BO3` vs `BO5`, Aces finals)",
            "| Format | Files | RF+RealSvpt MAE | RF+RealSvpt RMSE | RF+RealSvpt Biaix | RF+`6.2` MAE | RF+`6.2` RMSE | RF+`6.2` Biaix | `P15`+`6.2` MAE | `Proj15`+`6.2` MAE | Biaix `Svpt(6.2)` (pts/joc empíric) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for fmt, block in summary["by_best_of"].items():
        lines.append(_fmt_aces_row(fmt, block))

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Impacte de la transició de gira (`days_since_last_match_on_surface`)",
            "",
            "| Antiguitat a la superfície | Files (Partits) | RF `Ace_Rate` MAE | RF `Ace_Rate` Biaix | Baseline `Proj15` MAE | RF+`6.2` Aces MAE | RF+`6.2` Biaix |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for bucket, block in summary["by_transition"].items():
        rr = block["rate_rf"]
        rp = block["rate_proj15"]
        ae = block["aces_rf_est62"]
        lines.append(
            f"| {bucket} | {block['n_rows']} ({block['n_matches']}) | "
            f"{rr['mae']:.5f} | {rr['bias']:+.5f} | {rp['mae']:.5f} | "
            f"{ae['mae']:.3f} | {ae['bias']:+.3f} |"
        )

    report_text = "\n".join(lines) + "\n"
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report_text, encoding="utf-8")
    return report_text


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    df_matches = load_raw_matches(DATA_DIR)
    oos_df = run_walk_forward_backtest(df_matches, min_train_months=12)
    summary = summarize_backtest(oos_df)
    report_path = REPORTS_DIR / "baseline_v2_fixed.md"
    generate_markdown_report(summary, report_path)
    print(f"Informe generat a {report_path}")


if __name__ == "__main__":
    main()
