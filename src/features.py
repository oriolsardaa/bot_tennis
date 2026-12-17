"""Strictly causal feature engineering with hierarchical priors and separate t+1 inference state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_GLOBAL_ACE_RATE,
    DEFAULT_GLOBAL_SVPT,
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
        # Deduplicate per player within train set so frequent players don't skew median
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
    """Fill missing Player_Height and Opponent_Height using a pre-fitted training median."""
    out = df.copy()
    out["Player_Height"] = pd.to_numeric(out["Player_Height"], errors="coerce").fillna(height_median)
    out["Opponent_Height"] = pd.to_numeric(out["Opponent_Height"], errors="coerce").fillna(height_median)
    return out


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

    Guarantees:
    - Future matches (or edits to future matches) never alter features of any past match.
    - Both players' perspectives in the same match read pre-match state BEFORE updating with that match.
    - Matches with svpt < MIN_SVPT_FOR_EMA (20) or W/O/DEF never pollute Ace_Rate EMAs.
    - Matches with RET / W/O / DEF / svpt < MIN_SVPT_FOR_EMA never pollute P_Svpt EMAs.
    - Final inference state reflects ALL completed matches up to and including the final match t.
    """
    if df_matches.empty:
        return FeatureBuildResult(df_features=pd.DataFrame(), inference_state={})

    ordered = df_matches.sort_values(
        by=["Date", "tourney_id", "round_rank", "match_num", "match_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    st_buckets: dict[tuple[str, str], _PlayerStatBucket] = {}
    surf_buckets: dict[tuple[str, str], _PlayerStatBucket] = {}
    global_st: dict[str, _GlobalStatBucket] = {}
    global_surf: dict[str, _GlobalStatBucket] = {}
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
        # Aces allowed by winner = loser's ace rate against winner, and vice versa
        w_allowed_rate = l_ace_rate
        l_allowed_rate = w_ace_rate

        g_st = global_st.get(surface_type)
        g_sf = global_surf.get(surface)

        # 1) READ strictly pre-match causal features for BOTH winner and loser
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
            p_sf = surf_buckets.get((p_name, surface))
            o_st = st_buckets.get((o_name, surface_type))
            o_sf = surf_buckets.get((o_name, surface))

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

            days_since = (
                int((date_val - p_st.last_match_date).days)
                if (p_st is not None and p_st.last_match_date is not None)
                else np.nan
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
                    "Player_Hand": p_hand,
                    "Opponent_Hand": o_hand,
                    "P_Hand_Enc": HAND_ENCODING.get(p_hand, HAND_ENCODING["U"]),
                    "O_Hand_Enc": HAND_ENCODING.get(o_hand, HAND_ENCODING["U"]),
                    "P_Ace_Rate_15": p_ace_15,
                    "P_Ace_Rate_5": p_ace_5,
                    "P_Allowed_Rate_15": p_allowed_15,
                    "P_Allowed_Rate_5": p_allowed_5,
                    "Opp_Allowed_15": o_allowed_15,
                    "Opp_Allowed_5": o_allowed_5,
                    "Proj_Ace_15": (p_ace_15 + o_allowed_15) / 2.0,
                    "Proj_Ace_5": (p_ace_5 + o_allowed_5) / 2.0,
                    "P_Svpt_15": p_svpt_15,
                    "P_Svpt_5": p_svpt_5,
                    "P_Ace_Source": p_ace_src,
                    "P_Svpt_Source": p_svpt_src,
                    "Opp_Allowed_Source": o_allowed_src,
                    "P_Surface_Type_Matches": p_st.total_matches if p_st is not None else 0,
                    "days_since_last_match_on_surface": days_since,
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
        g_sf_bucket = global_surf.setdefault(surface, _GlobalStatBucket())

        for p_name, p_ht, p_hand, p_svpt, o_svpt, p_ace_rate, p_allowed_rate in (
            (w_name, w_ht, w_hand, w_svpt, l_svpt, w_ace_rate, w_allowed_rate),
            (l_name, l_ht, l_hand, l_svpt, w_svpt, l_ace_rate, l_allowed_rate),
        ):
            p_st = st_buckets.setdefault((p_name, surface_type), _PlayerStatBucket())
            p_sf = surf_buckets.setdefault((p_name, surface), _PlayerStatBucket())

            p_st.last_match_date = date_val
            p_st.total_matches += 1
            p_sf.last_match_date = date_val
            p_sf.total_matches += 1

            # Update player biometrics (latest observed valid height/hand)
            bio = player_bio.setdefault(p_name, {"height": None, "hand": "U"})
            if pd.notna(p_ht):
                bio["height"] = float(p_ht)
            if p_hand in {"L", "R"}:
                bio["hand"] = p_hand

            # Ace_Rate EMAs exclude walkovers/defaults and short matches (< 20 svpt)
            if (not is_wo_def) and (p_svpt >= MIN_SVPT_FOR_EMA):
                p_st.ace_15.update(p_ace_rate)
                p_st.ace_5.update(p_ace_rate)
                p_sf.ace_15.update(p_ace_rate)
                p_sf.ace_5.update(p_ace_rate)
                g_st_bucket.ace_rate.update(p_ace_rate)
                g_sf_bucket.ace_rate.update(p_ace_rate)
                global_all.ace_rate.update(p_ace_rate)

            if (not is_wo_def) and (o_svpt >= MIN_SVPT_FOR_EMA):
                p_st.allowed_15.update(p_allowed_rate)
                p_st.allowed_5.update(p_allowed_rate)
                p_sf.allowed_15.update(p_allowed_rate)
                p_sf.allowed_5.update(p_allowed_rate)
                g_st_bucket.allowed_rate.update(p_allowed_rate)
                g_sf_bucket.allowed_rate.update(p_allowed_rate)
                global_all.allowed_rate.update(p_allowed_rate)

            # P_Svpt EMAs explicitly exclude retirements (RET), W/O, DEF, and short matches
            if (not is_ret) and (not is_wo_def) and (p_svpt >= MIN_SVPT_FOR_EMA):
                p_st.svpt_15.update(p_svpt)
                p_st.svpt_5.update(p_svpt)
                p_sf.svpt_15.update(p_svpt)
                p_sf.svpt_5.update(p_svpt)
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
            for (player, surf), bucket in surf_buckets.items()
        },
        "global_surface_type": {
            surf_type: _snapshot_global(bucket) for surf_type, bucket in global_st.items()
        },
        "global_surface": {
            surf: _snapshot_global(bucket) for surf, bucket in global_surf.items()
        },
        "global_all": _snapshot_global(global_all),
        "dataset_max_date": ordered["Date"].max().strftime("%Y-%m-%d"),
        "dataset_min_date": ordered["Date"].min().strftime("%Y-%m-%d"),
        "total_matches": len(ordered),
    }

    return FeatureBuildResult(df_features=df_features, inference_state=inference_state)
