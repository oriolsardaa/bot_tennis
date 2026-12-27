"""Strictly causal feature engineering (V2 + winning V3 features) and separate t+1 inference state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_GLOBAL_ACE_RATE,
    DEFAULT_GLOBAL_SVPT,
    DEFAULT_SVPT_PER_GAME,
    EMA_SPAN_MEDIUM,
    EMA_SPAN_SHORT,
    FALLBACK_HEIGHT_CM,
    HAND_ENCODING,
    MIN_SVPT_FOR_EMA,
    SURFACE_ENCODING,
)


@dataclass
class _RunningEMA:
    """Exact pandas-compatible adjust=True recursive EMA state."""

    span: int
    num: float = 0.0
    den: float = 0.0
    count: int = 0

    def update(self, value: float) -> None:
        alpha = 2.0 / (self.span + 1.0)
        decay = 1.0 - alpha
        if self.count == 0:
            self.num = float(value)
            self.den = 1.0
        else:
            self.num = float(value) + decay * self.num
            self.den = 1.0 + decay * self.den
        self.count += 1

    def value(self) -> float | None:
        if self.count == 0 or self.den == 0.0:
            return None
        return self.num / self.den


@dataclass
class _RunningMean:
    """Strictly causal cumulative running mean (up to t-1)."""

    total: float = 0.0
    count: int = 0

    def update(self, value: float) -> None:
        self.total += float(value)
        self.count += 1

    def value(self) -> float | None:
        if self.count == 0:
            return None
        return self.total / self.count


@dataclass
class _PlayerStatBucket:
    """Tracks causal EMAs and activity timestamps for a player on a surface scope."""

    ace_15: _RunningEMA = field(default_factory=lambda: _RunningEMA(EMA_SPAN_MEDIUM))
    ace_5: _RunningEMA = field(default_factory=lambda: _RunningEMA(EMA_SPAN_SHORT))
    allowed_15: _RunningEMA = field(default_factory=lambda: _RunningEMA(EMA_SPAN_MEDIUM))
    allowed_5: _RunningEMA = field(default_factory=lambda: _RunningEMA(EMA_SPAN_SHORT))
    svpt_15: _RunningEMA = field(default_factory=lambda: _RunningEMA(EMA_SPAN_MEDIUM))
    svpt_5: _RunningEMA = field(default_factory=lambda: _RunningEMA(EMA_SPAN_SHORT))
    last_match_date: pd.Timestamp | None = None
    total_matches: int = 0


@dataclass
class _GlobalStatBucket:
    """Tracks causal global priors up to t-1."""

    ace_rate: _RunningMean = field(default_factory=_RunningMean)
    allowed_rate: _RunningMean = field(default_factory=_RunningMean)
    svpt: _RunningMean = field(default_factory=_RunningMean)


@dataclass
class FeatureBuildResult:
    """Separates causal training rows (shifted t-1) from current post-match inference state (t+1)."""

    df_features: pd.DataFrame
    inference_state: dict[str, Any]


def fit_height_median(df_train: pd.DataFrame) -> float:
    """Compute height median strictly from training rows (never touching test/future data)."""
    if df_train.empty or "Player_Height" not in df_train.columns:
        return FALLBACK_HEIGHT_CM

    if "Player" in df_train.columns:
        player_heights = (
            df_train[["Player", "Player_Height"]]
            .dropna(subset=["Player_Height"])
            .drop_duplicates(subset=["Player"], keep="last")["Player_Height"]
        )
    else:
        player_heights = df_train["Player_Height"].dropna()

    if player_heights.empty:
        return FALLBACK_HEIGHT_CM
    return float(player_heights.median())


def impute_heights(df: pd.DataFrame, height_median: float) -> pd.DataFrame:
    """Fill missing Player_Height and Opponent_Height using a pre-fitted training median and add height_diff."""
    out = df.copy()
    out["Player_Height"] = pd.to_numeric(out["Player_Height"], errors="coerce").fillna(height_median)
    out["Opponent_Height"] = pd.to_numeric(out["Opponent_Height"], errors="coerce").fillna(height_median)
    out["height_diff"] = out["Player_Height"] - out["Opponent_Height"]
    return out


def fit_debut_prior_table(df_train: pd.DataFrame) -> dict[str, Any]:
    """Fit debut/no-history conservative prior strictly on training rows."""
    comp = df_train[~df_train["is_incomplete"]] if "is_incomplete" in df_train.columns else df_train
    if comp.empty:
        return {"by_surf": {}, "global": DEFAULT_GLOBAL_ACE_RATE}

    debut_rows = comp[comp["P_Surface_Type_Matches"] == 0]
    by_surf: dict[str, float] = {}
    for st, sub in comp.groupby("Surface_Type"):
        deb_sub = debut_rows[debut_rows["Surface_Type"] == st]
        if len(deb_sub) >= 20:
            by_surf[str(st)] = float(deb_sub["Ace_Rate"].mean())
        else:
            by_surf[str(st)] = float(sub["Ace_Rate"].quantile(0.40))
    global_debut = (
        float(debut_rows["Ace_Rate"].mean())
        if len(debut_rows) >= 20
        else float(comp["Ace_Rate"].quantile(0.40))
    )
    return {"by_surf": by_surf, "global": global_debut}


def apply_debut_prior(df: pd.DataFrame, debut_table: dict[str, Any]) -> pd.DataFrame:
    """Replace global mean fallback for players with zero prior ATP history with conservative train debut prior."""
    out = df.copy()
    no_any = out["has_any_history"] == 0
    if no_any.any():
        prior_vals = out.loc[no_any, "Surface_Type"].map(debut_table.get("by_surf", {})).fillna(
            debut_table.get("global", DEFAULT_GLOBAL_ACE_RATE)
        )
        out.loc[no_any, "P_Ace_Rate_15_Sh"] = prior_vals
        out.loc[no_any, "P_Ace_Rate_5_Sh"] = prior_vals
        out.loc[no_any, "P_Any_Ace_15"] = prior_vals
        out.loc[no_any, "Proj_Ace_15_Sh"] = (
            out.loc[no_any, "P_Ace_Rate_15_Sh"] + out.loc[no_any, "Opp_Allowed_15_Sh"]
        ) / 2.0
        out.loc[no_any, "Proj_Ace_5_Sh"] = (
            out.loc[no_any, "P_Ace_Rate_5_Sh"] + out.loc[no_any, "Opp_Allowed_5_Sh"]
        ) / 2.0
    return out


def fit_svpt_per_game_table(df_train: pd.DataFrame) -> dict[str, Any]:
    """Fit surface-specific & best-of service points per game + Ace_Rate slope strictly on training rows."""
    if df_train.empty:
        return {
            "by_st": {},
            "by_sf": {},
            "by_st_bo": {},
            "global_pg": DEFAULT_SVPT_PER_GAME,
            "mean_rate_st": {},
            "ace_rate_slope": 0.0,
        }

    comp = df_train[(~df_train["is_incomplete"])].copy()
    if "total_games" not in comp.columns or comp["total_games"].isna().all():
        # Fallback if total_games isn't present
        if "SvGms_Made" in comp.columns and "SvGms_Opponent" in comp.columns:
            comp["total_games"] = comp["SvGms_Made"] + comp["SvGms_Opponent"]
        else:
            return {
                "by_st": {},
                "by_sf": {},
                "by_st_bo": {},
                "global_pg": DEFAULT_SVPT_PER_GAME,
                "mean_rate_st": {},
                "ace_rate_slope": 0.0,
            }

    comp = comp[comp["total_games"] > 0].copy()
    if comp.empty:
        return {
            "by_st": {},
            "by_sf": {},
            "by_st_bo": {},
            "global_pg": DEFAULT_SVPT_PER_GAME,
            "mean_rate_st": {},
            "ace_rate_slope": 0.0,
        }

    comp["emp_svpt_pg"] = comp["Svpt_Made"] / (comp["total_games"] / 2.0)
    by_st = {str(k): float(v) for k, v in comp.groupby("Surface_Type")["emp_svpt_pg"].mean().items()}
    by_sf = {str(k): float(v) for k, v in comp.groupby("Surface")["emp_svpt_pg"].mean().items()}
    by_st_bo = {
        f"{st}||{int(bo)}": float(v)
        for (st, bo), v in comp.groupby(["Surface_Type", "Best_of"])["emp_svpt_pg"].mean().items()
    }
    global_pg = float(comp["emp_svpt_pg"].mean())

    comp["base_st_bo"] = [
        by_st_bo.get(f"{st}||{int(bo)}", by_st.get(st, by_sf.get(sf, global_pg)))
        for st, bo, sf in zip(comp["Surface_Type"], comp["Best_of"], comp["Surface"])
    ]
    mean_rate_st = {str(k): float(v) for k, v in comp.groupby("Surface_Type")["Ace_Rate"].mean().items()}
    rate_centered = comp["Ace_Rate"] - comp["Surface_Type"].map(mean_rate_st).fillna(DEFAULT_GLOBAL_ACE_RATE)
    resid_pg = comp["emp_svpt_pg"] - comp["base_st_bo"]
    denom = float((rate_centered ** 2).sum())
    slope = float((rate_centered * resid_pg).sum() / denom) if denom > 0 else 0.0

    return {
        "by_st": by_st,
        "by_sf": by_sf,
        "by_st_bo": by_st_bo,
        "global_pg": global_pg,
        "mean_rate_st": mean_rate_st,
        "ace_rate_slope": slope,
    }


def predict_svpt_per_game(
    svpt_table: dict[str, Any],
    surface_type: str,
    surface: str,
    best_of: int,
    predicted_ace_rate: float,
) -> float:
    """Estimate expected service points per service game for a surface, BO format, and Ace_Rate."""
    if not svpt_table:
        return DEFAULT_SVPT_PER_GAME

    base_pg = svpt_table.get("by_st_bo", {}).get(
        f"{surface_type}||{int(best_of)}",
        svpt_table.get("by_st", {}).get(
            surface_type,
            svpt_table.get("by_sf", {}).get(surface, svpt_table.get("global_pg", DEFAULT_SVPT_PER_GAME)),
        ),
    )
    mean_rate = svpt_table.get("mean_rate_st", {}).get(surface_type, DEFAULT_GLOBAL_ACE_RATE)
    slope = float(svpt_table.get("ace_rate_slope", 0.0))
    adjusted = float(base_pg) + slope * (float(predicted_ace_rate) - float(mean_rate))
    return float(min(max(adjusted, 4.5), 8.0))


def _resolve_metric_with_hierarchy(
    st_bucket: _PlayerStatBucket | None,
    surf_bucket: _PlayerStatBucket | None,
    global_st: _GlobalStatBucket | None,
    global_surf: _GlobalStatBucket | None,
    global_all: _GlobalStatBucket,
    ema_attr: str,
    global_attr: str,
    fallback_const: float,
) -> tuple[float, str]:
    """Resolve metric via strict hierarchical fallback:
    (Player, Surface_Type) -> (Player, Surface) -> Global Surface_Type -> Global Surface -> Global All -> Const.
    """
    if st_bucket is not None:
        val = getattr(st_bucket, ema_attr).value()
        if val is not None:
            return val, "player_surface_type"

    if surf_bucket is not None:
        val = getattr(surf_bucket, ema_attr).value()
        if val is not None:
            return val, "player_surface"

    if global_st is not None:
        val = getattr(global_st, global_attr).value()
        if val is not None:
            return val, "global_surface_type"

    if global_surf is not None:
        val = getattr(global_surf, global_attr).value()
        if val is not None:
            return val, "global_surface"

    val = getattr(global_all, global_attr).value()
    if val is not None:
        return val, "global_all"

    return fallback_const, "prior_constant"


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
    prior_k: float,
) -> float:
    """Empirical Bayes shrinkage toward player's cross-surface speed-adjusted level."""
    base_global = g_st_val if g_st_val is not None else fallback_const
    speed_ratio = 1.0
    if g_st_val is not None and g_all_val is not None and g_all_val > 0:
        speed_ratio = g_st_val / g_all_val

    if any_val is not None and any_count > 0:
        any_adj = any_val * speed_ratio
    else:
        any_adj = base_global

    sf_adj = sf_val if (sf_val is not None and sf_count > 0) else any_adj
    prior_target = sf_adj if (sf_count > st_count and sf_val is not None) else any_adj

    if st_val is not None and st_count > 0:
        return float((st_count * st_val + prior_k * prior_target) / (st_count + prior_k))
    if sf_val is not None and sf_count > 0:
        return float((sf_count * sf_val + prior_k * any_adj) / (sf_count + prior_k))
    return float(any_adj)


def _snapshot_bucket(bucket: _PlayerStatBucket) -> dict[str, Any]:
    return {
        "ace_15": bucket.ace_15.value(),
        "ace_5": bucket.ace_5.value(),
        "allowed_15": bucket.allowed_15.value(),
        "allowed_5": bucket.allowed_5.value(),
        "svpt_15": bucket.svpt_15.value(),
        "svpt_5": bucket.svpt_5.value(),
        "last_match_date": bucket.last_match_date.strftime("%Y-%m-%d")
        if bucket.last_match_date is not None
        else None,
        "total_matches": bucket.total_matches,
        "ace_valid_matches": bucket.ace_15.count,
        "allowed_valid_matches": bucket.allowed_15.count,
        "svpt_valid_matches": bucket.svpt_15.count,
    }


def _snapshot_global(bucket: _GlobalStatBucket) -> dict[str, Any]:
    return {
        "ace_rate": bucket.ace_rate.value(),
        "allowed_rate": bucket.allowed_rate.value(),
        "svpt": bucket.svpt.value(),
        "ace_count": bucket.ace_rate.count,
        "svpt_count": bucket.svpt.count,
    }


def build_causal_features(df_matches: pd.DataFrame) -> FeatureBuildResult:
    """Build strictly causal (pre-match t-1) training features AND post-match (t+1) inference state.

    Includes all V2 columns plus winning V3 causal features (transition/rest, cross-surface
    Empirical Bayes shrinkage, opponent serve pressure, hand matchup, and height diff).
    """
    if df_matches.empty:
        return FeatureBuildResult(df_features=pd.DataFrame(), inference_state={})

    ordered = df_matches.sort_values(
        by=["Date", "tourney_id", "round_rank", "match_num", "match_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    # Optional pre-parsed total_games column if present
    has_total_games = "total_games" in ordered.columns

    st_buckets: dict[tuple[str, str], _PlayerStatBucket] = {}
    sf_buckets: dict[tuple[str, str], _PlayerStatBucket] = {}
    any_buckets: dict[str, _PlayerStatBucket] = {}
    global_st: dict[str, _GlobalStatBucket] = {}
    global_sf: dict[str, _GlobalStatBucket] = {}
    global_all = _GlobalStatBucket()
    player_bio: dict[str, dict[str, Any]] = {}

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
        total_games = float(row.total_games) if has_total_games and pd.notna(row.total_games) else np.nan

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
        w_svgms = float(row.w_SvGms) if pd.notna(row.w_SvGms) else np.nan
        l_svgms = float(row.l_SvGms) if pd.notna(row.l_SvGms) else np.nan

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
        surf_global_rate = (
            g_st_ace if g_st_ace is not None else (g_sf_ace if g_sf_ace is not None else DEFAULT_GLOBAL_ACE_RATE)
        )

        sides = (
            (1, w_name, l_name, w_ht, l_ht, w_hand, l_hand, w_ace, w_svpt, w_ace_rate, w_allowed_rate, l_ace, l_svpt, w_svgms, l_svgms),
            (0, l_name, w_name, l_ht, w_ht, l_hand, w_hand, l_ace, l_svpt, l_ace_rate, l_allowed_rate, w_ace, w_svpt, l_svgms, w_svgms),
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
            o_ace,
            o_svpt,
            p_svgms,
            o_svgms,
        ) in sides:
            p_st = st_buckets.get((p_name, surface_type))
            p_sf = sf_buckets.get((p_name, surface))
            p_any = any_buckets.get(p_name)

            o_st = st_buckets.get((o_name, surface_type))
            o_sf = sf_buckets.get((o_name, surface))
            o_any = any_buckets.get(o_name)

            # V2 raw hierarchical values
            p_ace_15, p_ace_src = _resolve_metric_with_hierarchy(
                p_st, p_sf, g_st, g_sf, global_all, "ace_15", "ace_rate", DEFAULT_GLOBAL_ACE_RATE
            )
            p_ace_5, _ = _resolve_metric_with_hierarchy(
                p_st, p_sf, g_st, g_sf, global_all, "ace_5", "ace_rate", DEFAULT_GLOBAL_ACE_RATE
            )
            p_allowed_15, _ = _resolve_metric_with_hierarchy(
                p_st, p_sf, g_st, g_sf, global_all, "allowed_15", "allowed_rate", DEFAULT_GLOBAL_ACE_RATE
            )
            p_allowed_5, _ = _resolve_metric_with_hierarchy(
                p_st, p_sf, g_st, g_sf, global_all, "allowed_5", "allowed_rate", DEFAULT_GLOBAL_ACE_RATE
            )
            p_svpt_15, p_svpt_src = _resolve_metric_with_hierarchy(
                p_st, p_sf, g_st, g_sf, global_all, "svpt_15", "svpt", DEFAULT_GLOBAL_SVPT
            )
            p_svpt_5, _ = _resolve_metric_with_hierarchy(
                p_st, p_sf, g_st, g_sf, global_all, "svpt_5", "svpt", DEFAULT_GLOBAL_SVPT
            )

            o_allowed_15, o_allowed_src = _resolve_metric_with_hierarchy(
                o_st, o_sf, g_st, g_sf, global_all, "allowed_15", "allowed_rate", DEFAULT_GLOBAL_ACE_RATE
            )
            o_allowed_5, _ = _resolve_metric_with_hierarchy(
                o_st, o_sf, g_st, g_sf, global_all, "allowed_5", "allowed_rate", DEFAULT_GLOBAL_ACE_RATE
            )

            # V3 Empirical Bayes shrunk cross-surface stats
            p_ace_15_sh = _shrink_value(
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
            p_ace_5_sh = _shrink_value(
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
            p_allw_15_sh = _shrink_value(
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
            o_allw_15_sh = _shrink_value(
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
            o_allw_5_sh = _shrink_value(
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
            o_ace_15_sh = _shrink_value(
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

            days_since = (
                int((date_val - p_st.last_match_date).days)
                if (p_st is not None and p_st.last_match_date is not None)
                else np.nan
            )
            days_any = (
                int((date_val - p_any.last_match_date).days)
                if (p_any is not None and p_any.last_match_date is not None)
                else np.nan
            )
            o_days_surf = (
                int((date_val - o_st.last_match_date).days)
                if (o_st is not None and o_st.last_match_date is not None)
                else np.nan
            )

            both_lefty = 1 if (p_hand == "L" and o_hand == "L") else 0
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
                float(p_any.ace_15.value())
                if (p_any is not None and p_any.ace_15.value() is not None)
                else float(surf_global_rate)
            )
            o_any_allw_15 = (
                float(o_any.allowed_15.value())
                if (o_any is not None and o_any.allowed_15.value() is not None)
                else float(surf_global_rate)
            )

            rows.append(
                {
                    "match_id": match_id,
                    "Date": date_val,
                    "tourney_id": str(row.tourney_id),
                    "tourney_name": str(row.tourney_name),
                    "round": str(row.round) if pd.notna(row.round) else "",
                    "round_rank": int(row.round_rank),
                    "match_num": int(row.match_num),
                    "Surface": surface,
                    "Indoor": indoor_int,
                    "Indoor_Code": str(row.Indoor_Code),
                    "Surface_Type": surface_type,
                    "Surface_Encoded": SURFACE_ENCODING[surface],
                    "Best_of": best_of,
                    "Player": p_name,
                    "Opponent": o_name,
                    "is_winner": is_winner,
                    "Player_Height": p_ht,
                    "Opponent_Height": o_ht,
                    "height_diff": p_ht - o_ht if (pd.notna(p_ht) and pd.notna(o_ht)) else np.nan,
                    "Player_Hand": p_hand,
                    "Opponent_Hand": o_hand,
                    "P_Hand_Enc": HAND_ENCODING.get(p_hand, HAND_ENCODING["U"]),
                    "O_Hand_Enc": HAND_ENCODING.get(o_hand, HAND_ENCODING["U"]),
                    "both_lefty": both_lefty,
                    "hand_matchup": hand_matchup,
                    "P_Ace_Rate_15": p_ace_15,
                    "P_Ace_Rate_5": p_ace_5,
                    "P_Allowed_Rate_15": p_allowed_15,
                    "P_Allowed_Rate_5": p_allowed_5,
                    "Opp_Allowed_15": o_allowed_15,
                    "Opp_Allowed_5": o_allowed_5,
                    "Proj_Ace_15": (p_ace_15 + o_allowed_15) / 2.0,
                    "Proj_Ace_5": (p_ace_5 + o_allowed_5) / 2.0,
                    "P_Ace_Rate_15_Sh": p_ace_15_sh,
                    "P_Ace_Rate_5_Sh": p_ace_5_sh,
                    "Opp_Allowed_15_Sh": o_allw_15_sh,
                    "Opp_Allowed_5_Sh": o_allw_5_sh,
                    "Opp_Ace_Rate_15_Sh": o_ace_15_sh,
                    "P_Allowed_Rate_15_Sh": p_allw_15_sh,
                    "Proj_Ace_15_Sh": (p_ace_15_sh + o_allw_15_sh) / 2.0,
                    "Proj_Ace_5_Sh": (p_ace_5_sh + o_allw_5_sh) / 2.0,
                    "P_Any_Ace_15": p_any_ace_15,
                    "Opp_Any_Allowed_15": o_any_allw_15,
                    "Surface_Global_Ace_Rate": float(surf_global_rate),
                    "P_Svpt_15": p_svpt_15,
                    "P_Svpt_5": p_svpt_5,
                    "P_Ace_Source": p_ace_src,
                    "P_Svpt_Source": p_svpt_src,
                    "Opp_Allowed_Source": o_allowed_src,
                    "P_Surface_Type_Matches": p_st_matches,
                    "P_Any_Matches": p_any_matches,
                    "Opp_Surface_Type_Matches": o_st_matches,
                    "days_since_last_match_on_surface": days_since,
                    "days_since_last_match_any": days_any,
                    "days_since_surface_log": float(np.log1p(min(days_since, 365.0))) if pd.notna(days_since) else float(np.log1p(365.0)),
                    "days_since_any_log": float(np.log1p(min(days_any, 365.0))) if pd.notna(days_any) else float(np.log1p(365.0)),
                    "opp_days_since_surface_log": float(np.log1p(min(o_days_surf, 365.0))) if pd.notna(o_days_surf) else float(np.log1p(365.0)),
                    "has_surface_history": 1 if p_st_matches > 0 else 0,
                    "has_any_history": 1 if p_any_matches > 0 else 0,
                    "opp_has_surface_history": 1 if o_st_matches > 0 else 0,
                    "surface_matches_log": float(np.log1p(p_st_matches)),
                    "any_matches_log": float(np.log1p(p_any_matches)),
                    "opp_surface_matches_log": float(np.log1p(o_st_matches)),
                    "total_games": total_games,
                    "Aces_Made": p_ace,
                    "Svpt_Made": p_svpt,
                    "Aces_Received": o_ace,
                    "Svpt_Opponent": o_svpt,
                    "SvGms_Made": p_svgms,
                    "SvGms_Opponent": o_svgms,
                    "Ace_Rate": p_ace_rate,
                    "Ace_Allowed_Rate": p_allowed_rate,
                    "is_retirement": is_ret,
                    "is_walkover_or_def": is_wo_def,
                    "is_short_match": (p_svpt < MIN_SVPT_FOR_EMA) or (o_svpt < MIN_SVPT_FOR_EMA),
                    "is_incomplete": is_ret or is_wo_def or (p_svpt < MIN_SVPT_FOR_EMA) or (o_svpt < MIN_SVPT_FOR_EMA),
                }
            )

        # 2) UPDATE causal state AFTER reading both players' features for match m
        g_st_bucket = global_st.setdefault(surface_type, _GlobalStatBucket())
        g_sf_bucket = global_sf.setdefault(surface, _GlobalStatBucket())

        for p_name, p_ht, p_hand, p_svpt, o_svpt, p_ace_rate, p_allowed_rate in (
            (w_name, w_ht, w_hand, w_svpt, l_svpt, w_ace_rate, w_allowed_rate),
            (l_name, l_ht, l_hand, l_svpt, w_svpt, l_ace_rate, l_allowed_rate),
        ):
            p_st = st_buckets.setdefault((p_name, surface_type), _PlayerStatBucket())
            p_sf = sf_buckets.setdefault((p_name, surface), _PlayerStatBucket())
            p_any = any_buckets.setdefault(p_name, _PlayerStatBucket())

            for b in (p_st, p_sf, p_any):
                b.last_match_date = date_val
                b.total_matches += 1

            bio = player_bio.setdefault(p_name, {"height": None, "hand": "U"})
            if pd.notna(p_ht):
                bio["height"] = float(p_ht)
            if p_hand in {"L", "R"}:
                bio["hand"] = p_hand

            if (not is_wo_def) and (p_svpt >= MIN_SVPT_FOR_EMA):
                for b in (p_st, p_sf, p_any):
                    b.ace_15.update(p_ace_rate)
                    b.ace_5.update(p_ace_rate)
                g_st_bucket.ace_rate.update(p_ace_rate)
                g_sf_bucket.ace_rate.update(p_ace_rate)
                global_all.ace_rate.update(p_ace_rate)

            if (not is_wo_def) and (o_svpt >= MIN_SVPT_FOR_EMA):
                for b in (p_st, p_sf, p_any):
                    b.allowed_15.update(p_allowed_rate)
                    b.allowed_5.update(p_allowed_rate)
                g_st_bucket.allowed_rate.update(p_allowed_rate)
                g_sf_bucket.allowed_rate.update(p_allowed_rate)
                global_all.allowed_rate.update(p_allowed_rate)

            if (not is_ret) and (not is_wo_def) and (p_svpt >= MIN_SVPT_FOR_EMA):
                for b in (p_st, p_sf, p_any):
                    b.svpt_15.update(p_svpt)
                    b.svpt_5.update(p_svpt)
                g_st_bucket.svpt.update(p_svpt)
                g_sf_bucket.svpt.update(p_svpt)
                global_all.svpt.update(p_svpt)

    df_features = pd.DataFrame(rows)

    inference_state: dict[str, Any] = {
        "players": sorted(player_bio.keys()),
        "player_bio": player_bio,
        "surface_type_stats": {
            f"{player}||{surf_type}": _snapshot_bucket(bucket)
            for (player, surf_type), bucket in st_buckets.items()
        },
        "surface_stats": {
            f"{player}||{surf}": _snapshot_bucket(bucket)
            for (player, surf), bucket in sf_buckets.items()
        },
        "any_surface_stats": {
            player: _snapshot_bucket(bucket) for player, bucket in any_buckets.items()
        },
        "global_surface_type": {
            surf_type: _snapshot_global(bucket) for surf_type, bucket in global_st.items()
        },
        "global_surface": {
            surf: _snapshot_global(bucket) for surf, bucket in global_sf.items()
        },
        "global_all": _snapshot_global(global_all),
        "dataset_max_date": ordered["Date"].max().strftime("%Y-%m-%d"),
        "dataset_min_date": ordered["Date"].min().strftime("%Y-%m-%d"),
        "total_matches": len(ordered),
    }

    return FeatureBuildResult(df_features=df_features, inference_state=inference_state)
