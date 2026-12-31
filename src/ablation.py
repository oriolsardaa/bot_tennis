"""Bloc 4A ablation experiments: step-by-step evaluation against Baseline V2."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from xgboost import XGBRegressor

from src.backtest import (
    compute_regression_metrics,
    generate_walk_forward_folds,
    parse_total_games_from_score,
)
from src.config import (
    DATA_DIR,
    DEFAULT_GLOBAL_ACE_RATE,
    DEFAULT_GLOBAL_SVPT,
    DEFAULT_SVPT_PER_GAME,
    EMA_SPAN_MEDIUM,
    EMA_SPAN_SHORT,
    HAND_ENCODING,
    MIN_SVPT_FOR_EMA,
    MODEL_FEATURES,
    REPORTS_DIR,
    RF_MODEL_PARAMS,
    SURFACE_ENCODING,
)
from src.data_loader import load_raw_matches
from src.features import _GlobalStatBucket, _PlayerStatBucket, fit_height_median, impute_heights

logger = logging.getLogger(__name__)


def _shrink_value(
    st_val: float | None,
    st_count: int,
    sf_val: float | None,
    sf_count: int,
    any_val: float | None,
    any_count: int,
    g_st_val: float | None,
    g_all_val: float | None,
    fallback_const: float,
    prior_k: float = 4.0,
) -> tuple[float, float]:
    """Return (raw_hierarchical, surface_speed_shrunk_estimate).

    When a player lacks surface_type history (st_count == 0) or has small sample,
    blend with their cross-surface ability adjusted by surface speed ratio
    (g_st / g_all), rather than jumping straight to the ATP global mean.
    """
    base_global = g_st_val if g_st_val is not None else fallback_const
    speed_ratio = 1.0
    if g_st_val is not None and g_all_val is not None and g_all_val > 0:
        speed_ratio = g_st_val / g_all_val

    if any_val is not None and any_count > 0:
        any_adj = any_val * speed_ratio
    else:
        any_adj = base_global

    if sf_val is not None and sf_count > 0:
        sf_adj = sf_val
    else:
        sf_adj = any_adj

    # Raw hierarchical (same concept as V2)
    if st_val is not None and st_count > 0:
        raw_h = st_val
    elif sf_val is not None and sf_count > 0:
        raw_h = sf_val
    else:
        raw_h = base_global

    # Empirical Bayes shrinkage toward player's cross-surface speed-adjusted level
    prior_target = sf_adj if (sf_count > st_count and sf_val is not None) else any_adj
    if st_val is not None and st_count > 0:
        shrunk = (st_count * st_val + prior_k * prior_target) / (st_count + prior_k)
    elif sf_val is not None and sf_count > 0:
        shrunk = (sf_count * sf_val + prior_k * any_adj) / (sf_count + prior_k)
    else:
        shrunk = any_adj

    return float(raw_h), float(shrunk)


def extract_v3_causal_dataset(df_matches: pd.DataFrame) -> pd.DataFrame:
    """Single-pass strictly causal t-1 feature table for all V2 + candidate V3 features."""
    ordered = df_matches.sort_values(
        by=["Date", "tourney_id", "round_rank", "match_num", "match_id"],
        kind="mergesort",
    ).reset_index(drop=True)
    ordered = ordered.copy()
    ordered["total_games"] = ordered["score"].map(parse_total_games_from_score)
    ordered["total_games"] = ordered["total_games"].fillna(ordered["w_SvGms"] + ordered["l_SvGms"])

    st_buckets: dict[tuple[str, str], _PlayerStatBucket] = {}
    sf_buckets: dict[tuple[str, str], _PlayerStatBucket] = {}
    any_buckets: dict[str, _PlayerStatBucket] = {}
    global_st: dict[str, _GlobalStatBucket] = {}
    global_sf: dict[str, _GlobalStatBucket] = {}
    global_all = _GlobalStatBucket()

    rows: list[dict[str, Any]] = []

    for row in ordered.itertuples(index=False):
        match_id = str(row.match_id)
        date_val = pd.Timestamp(row.Date)
        surface = str(row.Surface)
        indoor_int = int(row.Indoor)
        surface_type = str(row.Surface_Type)
        best_of = int(row.best_of)
        is_ret = bool(row.is_retirement)
        is_wo_def = bool(row.is_walkover_or_def)
        total_games = float(row.total_games)

        w_name = str(row.winner_name)
        l_name = str(row.loser_name)
        w_ht = float(row.winner_ht) if pd.notna(row.winner_ht) else np.nan
        l_ht = float(row.loser_ht) if pd.notna(row.loser_ht) else np.nan
        w_hand = str(row.winner_hand_clean)
        l_hand = str(row.loser_hand_clean)

        w_ace = float(row.w_ace)
        w_svpt = float(row.w_svpt)
        l_ace = float(row.l_ace)
        l_svpt = float(row.l_svpt)

        w_ace_rate = w_ace / w_svpt
        l_ace_rate = l_ace / l_svpt
        w_allowed_rate = l_ace_rate
        l_allowed_rate = w_ace_rate

        g_st = global_st.get(surface_type)
        g_sf = global_sf.get(surface)
        g_st_ace = g_st.ace_rate.value() if g_st is not None else None
        g_sf_ace = g_sf.ace_rate.value() if g_sf is not None else None
        g_all_ace = global_all.ace_rate.value()
        g_st_allw = g_st.allowed_rate.value() if g_st is not None else None
        g_all_allw = global_all.allowed_rate.value()
        g_st_svpt = g_st.svpt.value() if g_st is not None else None
        g_sf_svpt = g_sf.svpt.value() if g_sf is not None else None
        g_all_svpt = global_all.svpt.value()

        surf_global_rate = (
            g_st_ace if g_st_ace is not None else (g_sf_ace if g_sf_ace is not None else DEFAULT_GLOBAL_ACE_RATE)
        )

        sides = (
            (1, w_name, l_name, w_ht, l_ht, w_hand, l_hand, w_ace, w_svpt, w_ace_rate, w_allowed_rate, l_svpt),
            (0, l_name, w_name, l_ht, w_ht, l_hand, w_hand, l_ace, l_svpt, l_ace_rate, l_allowed_rate, w_svpt),
        )

        for (
            is_winner,
            p_name,
            o_name,
            p_ht,
            o_ht,
            p_hand,
            o_hand,
            p_ace,
            p_svpt,
            p_ace_rate,
            p_allowed_rate,
            o_svpt,
        ) in sides:
            p_st = st_buckets.get((p_name, surface_type))
            p_sf = sf_buckets.get((p_name, surface))
            p_any = any_buckets.get(p_name)

            o_st = st_buckets.get((o_name, surface_type))
            o_sf = sf_buckets.get((o_name, surface))
            o_any = any_buckets.get(o_name)

            # Player ace stats (raw hierarchical + shrunk cross-surface)
            p_ace_15, p_ace_15_sh = _shrink_value(
                p_st.ace_15.value() if p_st else None,
                p_st.ace_15.count if p_st else 0,
                p_sf.ace_15.value() if p_sf else None,
                p_sf.ace_15.count if p_sf else 0,
                p_any.ace_15.value() if p_any else None,
                p_any.ace_15.count if p_any else 0,
                g_st_ace or g_sf_ace,
                g_all_ace,
                DEFAULT_GLOBAL_ACE_RATE,
                prior_k=4.0,
            )
            p_ace_5, p_ace_5_sh = _shrink_value(
                p_st.ace_5.value() if p_st else None,
                p_st.ace_5.count if p_st else 0,
                p_sf.ace_5.value() if p_sf else None,
                p_sf.ace_5.count if p_sf else 0,
                p_any.ace_5.value() if p_any else None,
                p_any.ace_5.count if p_any else 0,
                g_st_ace or g_sf_ace,
                g_all_ace,
                DEFAULT_GLOBAL_ACE_RATE,
                prior_k=2.5,
            )
            p_allw_15, p_allw_15_sh = _shrink_value(
                p_st.allowed_15.value() if p_st else None,
                p_st.allowed_15.count if p_st else 0,
                p_sf.allowed_15.value() if p_sf else None,
                p_sf.allowed_15.count if p_sf else 0,
                p_any.allowed_15.value() if p_any else None,
                p_any.allowed_15.count if p_any else 0,
                g_st_allw,
                g_all_allw,
                DEFAULT_GLOBAL_ACE_RATE,
                prior_k=4.0,
            )
            p_svpt_15, _ = _shrink_value(
                p_st.svpt_15.value() if p_st else None,
                p_st.svpt_15.count if p_st else 0,
                p_sf.svpt_15.value() if p_sf else None,
                p_sf.svpt_15.count if p_sf else 0,
                p_any.svpt_15.value() if p_any else None,
                p_any.svpt_15.count if p_any else 0,
                g_st_svpt or g_sf_svpt,
                g_all_svpt,
                DEFAULT_GLOBAL_SVPT,
                prior_k=3.0,
            )
            p_svpt_5, _ = _shrink_value(
                p_st.svpt_5.value() if p_st else None,
                p_st.svpt_5.count if p_st else 0,
                p_sf.svpt_5.value() if p_sf else None,
                p_sf.svpt_5.count if p_sf else 0,
                p_any.svpt_5.value() if p_any else None,
                p_any.svpt_5.count if p_any else 0,
                g_st_svpt or g_sf_svpt,
                g_all_svpt,
                DEFAULT_GLOBAL_SVPT,
                prior_k=2.0,
            )

            # Opponent ace & allowed stats
            o_allw_15, o_allw_15_sh = _shrink_value(
                o_st.allowed_15.value() if o_st else None,
                o_st.allowed_15.count if o_st else 0,
                o_sf.allowed_15.value() if o_sf else None,
                o_sf.allowed_15.count if o_sf else 0,
                o_any.allowed_15.value() if o_any else None,
                o_any.allowed_15.count if o_any else 0,
                g_st_allw,
                g_all_allw,
                DEFAULT_GLOBAL_ACE_RATE,
                prior_k=4.0,
            )
            o_allw_5, o_allw_5_sh = _shrink_value(
                o_st.allowed_5.value() if o_st else None,
                o_st.allowed_5.count if o_st else 0,
                o_sf.allowed_5.value() if o_sf else None,
                o_sf.allowed_5.count if o_sf else 0,
                o_any.allowed_5.value() if o_any else None,
                o_any.allowed_5.count if o_any else 0,
                g_st_allw,
                g_all_allw,
                DEFAULT_GLOBAL_ACE_RATE,
                prior_k=2.5,
            )
            o_ace_15, o_ace_15_sh = _shrink_value(
                o_st.ace_15.value() if o_st else None,
                o_st.ace_15.count if o_st else 0,
                o_sf.ace_15.value() if o_sf else None,
                o_sf.ace_15.count if o_sf else 0,
                o_any.ace_15.value() if o_any else None,
                o_any.ace_15.count if o_any else 0,
                g_st_ace or g_sf_ace,
                g_all_ace,
                DEFAULT_GLOBAL_ACE_RATE,
                prior_k=4.0,
            )

            p_st_matches = p_st.total_matches if p_st is not None else 0
            p_any_matches = p_any.total_matches if p_any is not None else 0
            o_st_matches = o_st.total_matches if o_st is not None else 0
            o_any_matches = o_any.total_matches if o_any is not None else 0

            p_days_surf = (
                int((date_val - p_st.last_match_date).days)
                if (p_st is not None and p_st.last_match_date is not None)
                else np.nan
            )
            p_days_any = (
                int((date_val - p_any.last_match_date).days)
                if (p_any is not None and p_any.last_match_date is not None)
                else np.nan
            )
            o_days_surf = (
                int((date_val - o_st.last_match_date).days)
                if (o_st is not None and o_st.last_match_date is not None)
                else np.nan
            )
            o_days_any = (
                int((date_val - o_any.last_match_date).days)
                if (o_any is not None and o_any.last_match_date is not None)
                else np.nan
            )

            both_lefty = 1 if (p_hand == "L" and o_hand == "L") else 0
            p_is_lefty = 1 if p_hand == "L" else 0
            o_is_lefty = 1 if o_hand == "L" else 0
            hand_unk = 1 if ("U" in {p_hand, o_hand}) else 0
            if "U" in {p_hand, o_hand}:
                hand_matchup = 4
            elif p_hand == "R" and o_hand == "R":
                hand_matchup = 0
            elif p_hand == "R" and o_hand == "L":
                hand_matchup = 1
            elif p_hand == "L" and o_hand == "R":
                hand_matchup = 2
            else:
                hand_matchup = 3

            p_any_ace_15 = (
                p_any.ace_15.value()
                if (p_any is not None and p_any.ace_15.value() is not None)
                else surf_global_rate
            )
            o_any_allw_15 = (
                o_any.allowed_15.value()
                if (o_any is not None and o_any.allowed_15.value() is not None)
                else surf_global_rate
            )

            rows.append(
                {
                    "match_id": match_id,
                    "Date": date_val,
                    "Surface": surface,
                    "Indoor": indoor_int,
                    "Surface_Type": surface_type,
                    "Surface_Encoded": SURFACE_ENCODING[surface],
                    "Best_of": best_of,
                    "Player": p_name,
                    "Opponent": o_name,
                    "is_winner": is_winner,
                    "Player_Height": p_ht,
                    "Opponent_Height": o_ht,
                    "P_Hand_Enc": HAND_ENCODING.get(p_hand, HAND_ENCODING["U"]),
                    "O_Hand_Enc": HAND_ENCODING.get(o_hand, HAND_ENCODING["U"]),
                    "P_Ace_Rate_15": p_ace_15,
                    "P_Ace_Rate_5": p_ace_5,
                    "P_Allowed_Rate_15": p_allw_15,
                    "Opp_Allowed_15": o_allw_15,
                    "Opp_Allowed_5": o_allw_5,
                    "Opp_Ace_Rate_15": o_ace_15,
                    "Proj_Ace_15": (p_ace_15 + o_allw_15) / 2.0,
                    "Proj_Ace_5": (p_ace_5 + o_allw_5) / 2.0,
                    # Shrunk cross-surface versions
                    "P_Ace_Rate_15_Sh": p_ace_15_sh,
                    "P_Ace_Rate_5_Sh": p_ace_5_sh,
                    "Opp_Allowed_15_Sh": o_allw_15_sh,
                    "Opp_Allowed_5_Sh": o_allw_5_sh,
                    "Opp_Ace_Rate_15_Sh": o_ace_15_sh,
                    "P_Allowed_Rate_15_Sh": p_allw_15_sh,
                    "Proj_Ace_15_Sh": (p_ace_15_sh + o_allw_15_sh) / 2.0,
                    "Proj_Ace_5_Sh": (p_ace_5_sh + o_allw_5_sh) / 2.0,
                    "P_Any_Ace_15": float(p_any_ace_15),
                    "Opp_Any_Allowed_15": float(o_any_allw_15),
                    "Surface_Global_Ace_Rate": float(surf_global_rate),
                    "P_Svpt_15": p_svpt_15,
                    "P_Svpt_5": p_svpt_5,
                    # Transition & activity features
                    "P_Surface_Type_Matches": p_st_matches,
                    "P_Any_Matches": p_any_matches,
                    "Opp_Surface_Type_Matches": o_st_matches,
                    "Opp_Any_Matches": o_any_matches,
                    "days_since_last_match_on_surface": p_days_surf,
                    "days_since_last_match_any": p_days_any,
                    "days_since_surface_log": float(np.log1p(min(p_days_surf, 365.0))) if pd.notna(p_days_surf) else float(np.log1p(365.0)),
                    "days_since_any_log": float(np.log1p(min(p_days_any, 365.0))) if pd.notna(p_days_any) else float(np.log1p(365.0)),
                    "opp_days_since_surface_log": float(np.log1p(min(o_days_surf, 365.0))) if pd.notna(o_days_surf) else float(np.log1p(365.0)),
                    "opp_days_since_any_log": float(np.log1p(min(o_days_any, 365.0))) if pd.notna(o_days_any) else float(np.log1p(365.0)),
                    "has_surface_history": 1 if p_st_matches > 0 else 0,
                    "has_any_history": 1 if p_any_matches > 0 else 0,
                    "opp_has_surface_history": 1 if o_st_matches > 0 else 0,
                    "surface_matches_log": float(np.log1p(p_st_matches)),
                    "any_matches_log": float(np.log1p(p_any_matches)),
                    "opp_surface_matches_log": float(np.log1p(o_st_matches)),
                    # Hand matchup
                    "both_lefty": both_lefty,
                    "p_is_lefty": p_is_lefty,
                    "o_is_lefty": o_is_lefty,
                    "hand_unk": hand_unk,
                    "hand_matchup": hand_matchup,
                    # Targets & eval metadata
                    "total_games": total_games,
                    "Aces_Made": p_ace,
                    "Svpt_Made": p_svpt,
                    "Ace_Rate": p_ace_rate,
                    "is_retirement": is_ret,
                    "is_walkover_or_def": is_wo_def,
                    "is_short_match": (p_svpt < MIN_SVPT_FOR_EMA) or (o_svpt < MIN_SVPT_FOR_EMA),
                    "is_incomplete": is_ret or is_wo_def or (p_svpt < MIN_SVPT_FOR_EMA) or (o_svpt < MIN_SVPT_FOR_EMA),
                }
            )

        # Update causal buckets AFTER reading
        g_st_b = global_st.setdefault(surface_type, _GlobalStatBucket())
        g_sf_b = global_sf.setdefault(surface, _GlobalStatBucket())

        for p_name, p_svpt, o_svpt, p_ace_rate, p_allowed_rate in (
            (w_name, w_svpt, l_svpt, w_ace_rate, w_allowed_rate),
            (l_name, l_svpt, w_svpt, l_ace_rate, l_allowed_rate),
        ):
            p_st = st_buckets.setdefault((p_name, surface_type), _PlayerStatBucket())
            p_sf = sf_buckets.setdefault((p_name, surface), _PlayerStatBucket())
            p_any = any_buckets.setdefault(p_name, _PlayerStatBucket())

            for b in (p_st, p_sf, p_any):
                b.last_match_date = date_val
                b.total_matches += 1

            if (not is_wo_def) and (p_svpt >= MIN_SVPT_FOR_EMA):
                for b in (p_st, p_sf, p_any):
                    b.ace_15.update(p_ace_rate)
                    b.ace_5.update(p_ace_rate)
                g_st_b.ace_rate.update(p_ace_rate)
                g_sf_b.ace_rate.update(p_ace_rate)
                global_all.ace_rate.update(p_ace_rate)

            if (not is_wo_def) and (o_svpt >= MIN_SVPT_FOR_EMA):
                for b in (p_st, p_sf, p_any):
                    b.allowed_15.update(p_allowed_rate)
                    b.allowed_5.update(p_allowed_rate)
                g_st_b.allowed_rate.update(p_allowed_rate)
                g_sf_b.allowed_rate.update(p_allowed_rate)
                global_all.allowed_rate.update(p_allowed_rate)

            if (not is_ret) and (not is_wo_def) and (p_svpt >= MIN_SVPT_FOR_EMA):
                for b in (p_st, p_sf, p_any):
                    b.svpt_15.update(p_svpt)
                    b.svpt_5.update(p_svpt)
                g_st_b.svpt.update(p_svpt)
                g_sf_b.svpt.update(p_svpt)
                global_all.svpt.update(p_svpt)

    df_out = pd.DataFrame(rows)
    df_out["surface_group"] = df_out["Surface_Type"].map(
        lambda s: s if s in {"Hard_O", "Hard_I"} else ("Clay" if str(s).startswith("Clay") else "Grass")
    )
    df_out["transition_bucket"] = df_out.apply(
        lambda r: "Sense historial"
        if (int(r["P_Surface_Type_Matches"]) == 0 or pd.isna(r["days_since_last_match_on_surface"]))
        else ("<= 14 dies" if float(r["days_since_last_match_on_surface"]) <= 14 else ("15-60 dies" if float(r["days_since_last_match_on_surface"]) <= 60 else "> 60 dies")),
        axis=1,
    )
    return df_out


def _fit_train_debut_prior_table(train_df: pd.DataFrame) -> dict[str, Any]:
    """Fit debut/no-history conservative prior (quantile + height adjustment) strictly on train rows."""
    comp = train_df[~train_df["is_incomplete"]].copy()
    debut_rows = comp[comp["P_Surface_Type_Matches"] == 0]
    by_surf_q: dict[str, float] = {}
    for st, sub in comp.groupby("Surface_Type"):
        deb_sub = debut_rows[debut_rows["Surface_Type"] == st]
        if len(deb_sub) >= 20:
            by_surf_q[str(st)] = float(deb_sub["Ace_Rate"].mean())
        else:
            by_surf_q[str(st)] = float(sub["Ace_Rate"].quantile(0.40))
    global_debut = float(debut_rows["Ace_Rate"].mean()) if len(debut_rows) >= 20 else float(comp["Ace_Rate"].quantile(0.40))
    return {"by_surf": by_surf_q, "global": global_debut}


def _apply_debut_prior(df: pd.DataFrame, debut_table: dict[str, Any]) -> pd.DataFrame:
    """Replace global mean fallback for players with zero prior ATP history with train debut prior."""
    out = df.copy()
    no_any = out["has_any_history"] == 0
    if no_any.any():
        prior_vals = out.loc[no_any, "Surface_Type"].map(debut_table["by_surf"]).fillna(debut_table["global"])
        out.loc[no_any, "P_Ace_Rate_15_Sh"] = prior_vals
        out.loc[no_any, "P_Ace_Rate_5_Sh"] = prior_vals
        out.loc[no_any, "P_Any_Ace_15"] = prior_vals
        out.loc[no_any, "Proj_Ace_15_Sh"] = (out.loc[no_any, "P_Ace_Rate_15_Sh"] + out.loc[no_any, "Opp_Allowed_15_Sh"]) / 2.0
        out.loc[no_any, "Proj_Ace_5_Sh"] = (out.loc[no_any, "P_Ace_Rate_5_Sh"] + out.loc[no_any, "Opp_Allowed_5_Sh"]) / 2.0
    return out


def _fit_svpt_per_game_models(train_df: pd.DataFrame) -> dict[str, Any]:
    """Fit causal service-points-per-game estimators strictly on complete train matches."""
    comp = train_df[(~train_df["is_incomplete"]) & (train_df["total_games"] > 0)].copy()
    comp["emp_svpt_pg"] = comp["Svpt_Made"] / (comp["total_games"] / 2.0)

    by_st = comp.groupby("Surface_Type")["emp_svpt_pg"].mean().to_dict()
    by_sf = comp.groupby("Surface")["emp_svpt_pg"].mean().to_dict()
    by_st_bo = comp.groupby(["Surface_Type", "Best_of"])["emp_svpt_pg"].mean().to_dict()
    global_pg = float(comp["emp_svpt_pg"].mean())

    # Fit linear Ace_Rate adjustment inside each Surface_Type: emp_svpt_pg - base_st_bo ~ slope * (Ace_Rate - mean_rate_st)
    comp["base_st_bo"] = [
        by_st_bo.get((st, bo), by_st.get(st, by_sf.get(sf, global_pg)))
        for st, bo, sf in zip(comp["Surface_Type"], comp["Best_of"], comp["Surface"])
    ]
    mean_rate_st = comp.groupby("Surface_Type")["Ace_Rate"].mean().to_dict()
    comp["rate_centered"] = comp["Ace_Rate"] - comp["Surface_Type"].map(mean_rate_st).fillna(0.08)
    comp["resid_pg"] = comp["emp_svpt_pg"] - comp["base_st_bo"]

    denom = float((comp["rate_centered"] ** 2).sum())
    slope = float((comp["rate_centered"] * comp["resid_pg"]).sum() / denom) if denom > 0 else 0.0

    return {
        "by_st": by_st,
        "by_sf": by_sf,
        "by_st_bo": by_st_bo,
        "global_pg": global_pg,
        "mean_rate_st": mean_rate_st,
        "ace_rate_slope": slope,
    }


def _make_estimator(algo: str):
    if algo == "rf_v2":
        return RandomForestRegressor(**RF_MODEL_PARAMS)
    if algo == "rf_reg":
        return RandomForestRegressor(n_estimators=250, max_depth=10, min_samples_leaf=12, random_state=42, n_jobs=-1)
    if algo == "hist_gbm":
        return HistGradientBoostingRegressor(
            max_iter=250,
            max_depth=5,
            min_samples_leaf=40,
            learning_rate=0.04,
            l2_regularization=2.0,
            random_state=42,
        )
    if algo == "xgb":
        return XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=20,
            reg_lambda=3.0,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
    if algo == "lgbm":
        return LGBMRegressor(
            n_estimators=300,
            max_depth=5,
            num_leaves=24,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=40,
            reg_lambda=2.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
    raise ValueError(f"Unknown algorithm: {algo}")


def evaluate_walk_forward_experiment(
    df_matches: pd.DataFrame,
    df_causal: pd.DataFrame,
    folds: list[Any],
    feature_cols: list[str],
    algo: str = "rf_v2",
    use_debut_prior: bool = False,
    add_height_diff: bool = False,
) -> pd.DataFrame:
    """Evaluate one feature set + algorithm across exact same 34 walk-forward folds."""
    oos_frames: list[pd.DataFrame] = []

    for fold in folds:
        train_set = set(fold.train_match_ids)
        test_set = set(fold.test_match_ids)

        train_rows = df_causal[df_causal["match_id"].isin(train_set)].copy()
        test_rows = df_causal[df_causal["match_id"].isin(test_set)].copy()

        train_valid = train_rows[
            (~train_rows["is_walkover_or_def"]) & (train_rows["Svpt_Made"] >= MIN_SVPT_FOR_EMA)
        ].copy()

        height_median = fit_height_median(train_valid)
        train_valid = impute_heights(train_valid, height_median)
        test_rows = impute_heights(test_rows, height_median)

        if add_height_diff:
            train_valid["height_diff"] = train_valid["Player_Height"] - train_valid["Opponent_Height"]
            test_rows["height_diff"] = test_rows["Player_Height"] - test_rows["Opponent_Height"]

        if use_debut_prior:
            debut_table = _fit_train_debut_prior_table(train_valid)
            train_valid = _apply_debut_prior(train_valid, debut_table)
            test_rows = _apply_debut_prior(test_rows, debut_table)

        svpt_models = _fit_svpt_per_game_models(train_valid)

        model = _make_estimator(algo)
        model.fit(train_valid[feature_cols], train_valid["Ace_Rate"])
        pred_rate = np.clip(model.predict(test_rows[feature_cols]), 0.0, 1.0)

        test_rows["fold_month"] = fold.fold_label
        test_rows["pred_rate"] = pred_rate
        test_rows["est_svpt_62"] = (test_rows["total_games"] / 2.0) * DEFAULT_SVPT_PER_GAME

        pg_surf = [
            svpt_models["by_st"].get(st, svpt_models["by_sf"].get(sf, svpt_models["global_pg"]))
            for st, sf in zip(test_rows["Surface_Type"], test_rows["Surface"])
        ]
        pg_surf_bo = [
            svpt_models["by_st_bo"].get((st, bo), svpt_models["by_st"].get(st, svpt_models["by_sf"].get(sf, svpt_models["global_pg"])))
            for st, bo, sf in zip(test_rows["Surface_Type"], test_rows["Best_of"], test_rows["Surface"])
        ]
        mean_r_st = test_rows["Surface_Type"].map(svpt_models["mean_rate_st"]).fillna(0.08).to_numpy()
        pg_surf_bo_ace = np.clip(
            np.asarray(pg_surf_bo) + svpt_models["ace_rate_slope"] * (pred_rate - mean_r_st),
            4.5,
            8.0,
        )

        half_games = test_rows["total_games"].to_numpy() / 2.0
        test_rows["est_svpt_surf"] = half_games * np.asarray(pg_surf)
        test_rows["est_svpt_surf_bo"] = half_games * np.asarray(pg_surf_bo)
        test_rows["est_svpt_surf_bo_ace"] = half_games * pg_surf_bo_ace

        test_rows["pred_aces_62"] = pred_rate * test_rows["est_svpt_62"]
        test_rows["pred_aces_surf"] = pred_rate * test_rows["est_svpt_surf"]
        test_rows["pred_aces_surf_bo"] = pred_rate * test_rows["est_svpt_surf_bo"]
        test_rows["pred_aces_surf_bo_ace"] = pred_rate * test_rows["est_svpt_surf_bo_ace"]
        test_rows["pred_aces_real_svpt"] = pred_rate * test_rows["Svpt_Made"]

        oos_frames.append(test_rows)

    return pd.concat(oos_frames, ignore_index=True)


def _summarize_experiment(name: str, oos_df: pd.DataFrame, aces_col: str = "pred_aces_62") -> dict[str, Any]:
    comp = oos_df[~oos_df["is_incomplete"]].copy()
    rate_m = compute_regression_metrics(comp["Ace_Rate"], comp["pred_rate"])
    aces_m = compute_regression_metrics(comp["Aces_Made"], comp[aces_col])
    aces_real_m = compute_regression_metrics(comp["Aces_Made"], comp["pred_aces_real_svpt"])

    by_surf = {
        sg: compute_regression_metrics(sub["Ace_Rate"], sub["pred_rate"])
        for sg, sub in comp.groupby("surface_group")
    }
    by_surf_aces = {
        sg: compute_regression_metrics(sub["Aces_Made"], sub[aces_col])
        for sg, sub in comp.groupby("surface_group")
    }
    by_trans = {
        tb: compute_regression_metrics(sub["Ace_Rate"], sub["pred_rate"])
        for tb, sub in comp.groupby("transition_bucket")
    }
    by_trans_aces = {
        tb: compute_regression_metrics(sub["Aces_Made"], sub[aces_col])
        for tb, sub in comp.groupby("transition_bucket")
    }

    return {
        "name": name,
        "rate": rate_m,
        "aces": aces_m,
        "aces_real": aces_real_m,
        "by_surf": by_surf,
        "by_surf_aces": by_surf_aces,
        "by_trans": by_trans,
        "by_trans_aces": by_trans_aces,
    }


def run_all_4a_experiments(output_path: Path | str = REPORTS_DIR / "v3_ablation.md") -> list[dict[str, Any]]:
    """Run full Bloc 4A ablation suite and generate reports/v3_ablation.md."""
    df_matches = load_raw_matches(DATA_DIR)
    df_causal = extract_v3_causal_dataset(df_matches)
    folds = generate_walk_forward_folds(df_matches, min_train_months=12)

    # Feature sets
    fs_v2 = list(MODEL_FEATURES)
    fs_trans = fs_v2 + [
        "days_since_surface_log",
        "days_since_any_log",
        "has_surface_history",
        "surface_matches_log",
    ]
    fs_trans_opp = fs_trans + [
        "opp_days_since_surface_log",
        "opp_has_surface_history",
        "opp_surface_matches_log",
    ]
    fs_hands = fs_v2 + [
        "both_lefty",
        "hand_matchup",
        "height_diff",
    ]
    fs_cross = [
        "Proj_Ace_15_Sh",
        "Proj_Ace_5_Sh",
        "P_Ace_Rate_15_Sh",
        "P_Ace_Rate_5_Sh",
        "Opp_Allowed_15_Sh",
        "Opp_Allowed_5_Sh",
        "Opp_Ace_Rate_15_Sh",
        "P_Allowed_Rate_15_Sh",
        "P_Any_Ace_15",
        "Opp_Any_Allowed_15",
        "Surface_Global_Ace_Rate",
        "P_Svpt_15",
        "P_Svpt_5",
        "Player_Height",
        "Opponent_Height",
        "height_diff",
        "P_Hand_Enc",
        "O_Hand_Enc",
        "both_lefty",
        "hand_matchup",
        "Indoor",
        "Best_of",
        "Surface_Encoded",
    ]
    fs_all = fs_cross + [
        "days_since_surface_log",
        "days_since_any_log",
        "has_surface_history",
        "has_any_history",
        "surface_matches_log",
        "any_matches_log",
        "opp_days_since_surface_log",
        "opp_has_surface_history",
        "opp_surface_matches_log",
    ]

    results: list[dict[str, Any]] = []

    # 0. Baseline V2
    logger.info("Running B0: Baseline V2 (RF, 11 features, 6.2 const)...")
    oos_b0 = evaluate_walk_forward_experiment(df_matches, df_causal, folds, fs_v2, algo="rf_v2")
    results.append(_summarize_experiment("B0: Baseline V2 (RF, 6.2 const)", oos_b0, aces_col="pred_aces_62"))

    # 1. FS1: Surface-specific svpt_per_game variants on B0 Ace_Rate predictions
    results.append(_summarize_experiment("FS1a: B0 + svpt_per_game(Surface_Type)", oos_b0, aces_col="pred_aces_surf"))
    results.append(_summarize_experiment("FS1b: B0 + svpt_per_game(Surface_Type, BO)", oos_b0, aces_col="pred_aces_surf_bo"))
    results.append(_summarize_experiment("FS1c: B0 + svpt_per_game(Surf, BO) + AceRate slope", oos_b0, aces_col="pred_aces_surf_bo_ace"))

    # Also inspect Svpt estimation metrics for FS1 variants
    comp_b0 = oos_b0[~oos_b0["is_incomplete"]]
    svpt_diag = {
        "const_62": compute_regression_metrics(comp_b0["Svpt_Made"], comp_b0["est_svpt_62"]),
        "surf": compute_regression_metrics(comp_b0["Svpt_Made"], comp_b0["est_svpt_surf"]),
        "surf_bo": compute_regression_metrics(comp_b0["Svpt_Made"], comp_b0["est_svpt_surf_bo"]),
        "surf_bo_ace": compute_regression_metrics(comp_b0["Svpt_Made"], comp_b0["est_svpt_surf_bo_ace"]),
    }

    # 2. FS2: Transition & rest features (RF)
    logger.info("Running FS2: Transition & rest features...")
    oos_fs2a = evaluate_walk_forward_experiment(df_matches, df_causal, folds, fs_trans, algo="rf_v2")
    results.append(_summarize_experiment("FS2a: V2 + Transició jugador (RF)", oos_fs2a, aces_col="pred_aces_surf_bo_ace"))

    oos_fs2b = evaluate_walk_forward_experiment(df_matches, df_causal, folds, fs_trans_opp, algo="rf_v2")
    results.append(_summarize_experiment("FS2b: V2 + Transició jugador i oponent (RF)", oos_fs2b, aces_col="pred_aces_surf_bo_ace"))

    # 3. FS3: Hands + Cross-serve + Shrunk & Debut prior (RF)
    logger.info("Running FS3: Hands, cross-serve, shrunk & debut prior...")
    oos_fs3_hands = evaluate_walk_forward_experiment(
        df_matches, df_causal, folds, fs_hands, algo="rf_v2", add_height_diff=True
    )
    results.append(_summarize_experiment("FS3a: V2 + Mans i height_diff (RF)", oos_fs3_hands, aces_col="pred_aces_surf_bo_ace"))

    oos_fs3_cross = evaluate_walk_forward_experiment(
        df_matches, df_causal, folds, fs_cross, algo="rf_v2", use_debut_prior=True, add_height_diff=True
    )
    results.append(_summarize_experiment("FS3b: Cross-serve + Fallback shrunk/debut (RF)", oos_fs3_cross, aces_col="pred_aces_surf_bo_ace"))

    oos_fs_all_rf = evaluate_walk_forward_experiment(
        df_matches, df_causal, folds, fs_all, algo="rf_v2", use_debut_prior=True, add_height_diff=True
    )
    results.append(_summarize_experiment("FS2+FS3: Conjunt complet (RF V2 params)", oos_fs_all_rf, aces_col="pred_aces_surf_bo_ace"))

    # 4. Algorithm comparison on FS2+FS3 (plus RF regularized)
    for algo_key, label in (
        ("rf_reg", "Algo: RandomForest regularitzat (FS2+FS3)"),
        ("hist_gbm", "Algo: HistGradientBoostingRegressor (FS2+FS3)"),
        ("xgb", "Algo: XGBRegressor (FS2+FS3)"),
        ("lgbm", "Algo: LGBMRegressor (FS2+FS3)"),
    ):
        logger.info("Running %s...", label)
        oos_algo = evaluate_walk_forward_experiment(
            df_matches, df_causal, folds, fs_all, algo=algo_key, use_debut_prior=True, add_height_diff=True
        )
        results.append(_summarize_experiment(label, oos_algo, aces_col="pred_aces_surf_bo_ace"))

    # Also test HistGBM / XGB / LGBM on V2 + FS2 vs FS2+FS3 to check sensitivity
    logger.info("Running HistGBM on FS_V2 only (control)...")
    oos_hgb_v2 = evaluate_walk_forward_experiment(df_matches, df_causal, folds, fs_v2, algo="hist_gbm")
    results.append(_summarize_experiment("Control: HistGBM sobre features V2 (11 vars)", oos_hgb_v2, aces_col="pred_aces_surf_bo_ace"))

    # Format Markdown report
    _write_ablation_report(results, svpt_diag, output_path)
    return results


def _write_ablation_report(
    results: list[dict[str, Any]],
    svpt_diag: dict[str, dict[str, float]],
    output_path: Path | str,
) -> None:
    lines: list[str] = [
        "# Bloc 4A — Experiments d'Ablació i Comparativa de Models (V3.0)",
        "",
        "Comparativa estrictament incremental sobre els mateixos **34 *folds* walk-forward** (`2024-02-05` → `2026-11-16`, `15.382` files completes / `7.691` partits) i aïllament per `match_id` que [baseline_v2_fixed.md](baseline_v2_fixed.md).",
        "",
        "## 1. Taula comparativa global (partits complets)",
        "",
        "| Experiment | `Ace_Rate` MAE | `Ace_Rate` RMSE | `Ace_Rate` Biaix | Aces Finals MAE | Aces Finals RMSE | Aces Biaix | Millora MAE `Ace_Rate` vs B0 | Millora MAE Aces vs B0 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    b0_rate_mae = results[0]["rate"]["mae"]
    b0_aces_mae = results[0]["aces"]["mae"]

    for r in results:
        rm = r["rate"]
        am = r["aces"]
        d_rate = (b0_rate_mae - rm["mae"]) / b0_rate_mae * 100.0
        d_aces = (b0_aces_mae - am["mae"]) / b0_aces_mae * 100.0
        lines.append(
            f"| {r['name']} | {rm['mae']:.5f} | {rm['rmse']:.5f} | {rm['bias']:+.5f} | "
            f"{am['mae']:.3f} | {am['rmse']:.3f} | {am['bias']:+.3f} | "
            f"{d_rate:+.2f}% | {d_aces:+.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 2. Diagnòstic de punts de servei estimats (`FS1`: `6.2` vs causal per superfície/BO/Ace_Rate)",
            "",
            "| Mètode estimació `Svpt_Made` | MAE (punts) | RMSE (punts) | Biaix (punts) |",
            "|---|---:|---:|---:|",
        ]
    )
    for k, label in (
        ("const_62", "Constant `6.2`"),
        ("surf", "Causal `Surface_Type`"),
        ("surf_bo", "Causal `(Surface_Type, Best_of)`"),
        ("surf_bo_ace", "Causal `(Surface_Type, Best_of)` + ajust `Ace_Rate`"),
    ):
        m = svpt_diag[k]
        lines.append(f"| {label} | {m['mae']:.3f} | {m['rmse']:.3f} | {m['bias']:+.3f} |")

    lines.extend(
        [
            "",
            "## 3. Desglossament per superfície i transició de gira (B0 vs Millors models)",
            "",
            "### `Ace_Rate` MAE (i Aces MAE) per Superfície",
            "| Model | `Hard_O` Rate (Aces) | `Hard_I` Rate (Aces) | `Clay` Rate (Aces) | `Grass` Rate (Aces) |",
            "|---|---|---|---|---|",
        ]
    )
    for r in results:
        bs = r["by_surf"]
        ba = r["by_surf_aces"]
        lines.append(
            f"| {r['name']} | "
            f"{bs['Hard_O']['mae']:.5f} ({ba['Hard_O']['mae']:.3f}) | "
            f"{bs['Hard_I']['mae']:.5f} ({ba['Hard_I']['mae']:.3f}) | "
            f"{bs['Clay']['mae']:.5f} ({ba['Clay']['mae']:.3f}) | "
            f"{bs['Grass']['mae']:.5f} ({ba['Grass']['mae']:.3f}) |"
        )

    lines.extend(
        [
            "",
            "### `Ace_Rate` MAE (i Biaix en Aces) per `days_since_last_match_on_surface`",
            "| Model | `<= 14 dies` | `15-60 dies` | `> 60 dies` | `Sense historial` |",
            "|---|---|---|---|---|",
        ]
    )
    for r in results:
        bt = r["by_trans"]
        bta = r["by_trans_aces"]
        lines.append(
            f"| {r['name']} | "
            f"{bt['<= 14 dies']['mae']:.5f} ({bta['<= 14 dies']['bias']:+.3f}) | "
            f"{bt['15-60 dies']['mae']:.5f} ({bta['15-60 dies']['bias']:+.3f}) | "
            f"{bt['> 60 dies']['mae']:.5f} ({bta['> 60 dies']['bias']:+.3f}) | "
            f"{bt['Sense historial']['mae']:.5f} ({bta['Sense historial']['bias']:+.3f}) |"
        )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run_all_4a_experiments()
