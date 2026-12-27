"""Fast inference engine with V3.0 causal features, NegBin probabilities, and fuzzy matching."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from src.calibration import (
    OverdispersionCalibrator,
    line_probs_from_samples,
    negbin_prob_over_under,
    simulate_match_aces,
)
from src.config import (
    DEFAULT_GLOBAL_ACE_RATE,
    DEFAULT_GLOBAL_SVPT,
    DEFAULT_SVPT_PER_GAME,
    GAME_LENGTH_REL_STD_BO3,
    GAME_LENGTH_REL_STD_BO5,
    HAND_ENCODING,
    MODEL_ARTIFACT_PATH,
    MODEL_FEATURES,
    SURFACE_ENCODING,
)
from src.data_loader import normalize_indoor, normalize_surface
from src.features import _shrink_value, predict_svpt_per_game

_MULTI_SPACE_RE = re.compile(r"\s+")


class PlayerNotFoundError(LookupError):
    """Raised when a player name cannot be resolved uniquely."""

    def __init__(
        self,
        query: str,
        suggestions: Sequence[str] = (),
        ambiguous: bool = False,
    ) -> None:
        self.query = query
        self.suggestions = list(suggestions)
        self.ambiguous = ambiguous
        if ambiguous and self.suggestions:
            msg = (
                f"Nom ambigu per a '{query}'. Coincidències trobades: "
                + ", ".join(self.suggestions)
            )
        elif self.suggestions:
            msg = (
                f"No s'ha trobat '{query}'. Potser volies dir: "
                + ", ".join(self.suggestions)
            )
        else:
            msg = f"No s'ha trobat cap jugador semblant a '{query}' a la base de dades."
        super().__init__(msg)


class InvalidSurfaceError(ValueError):
    """Raised when surface or indoor condition is invalid."""


def normalize_player_name(name: str) -> str:
    """Strip accents, normalize hyphens/whitespace, and lowercase."""
    decomposed = unicodedata.normalize("NFKD", str(name))
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = stripped.replace("-", " ").replace("'", " ").lower().strip()
    return _MULTI_SPACE_RE.sub(" ", cleaned)


def resolve_player_name(
    query: str,
    available_players: Sequence[str],
    auto_accept_score: float = 85.0,
    suggestion_cutoff: float = 55.0,
) -> str:
    """Resolve user-provided player query with accent normalization, surname check, and fuzzy matching."""
    cleaned_query = str(query).strip()
    if not cleaned_query:
        raise PlayerNotFoundError(query=cleaned_query)

    norm_query = normalize_player_name(cleaned_query)
    if not norm_query:
        raise PlayerNotFoundError(query=cleaned_query)

    norm_to_canonical: dict[str, str] = {}
    for canonical in available_players:
        norm_to_canonical[normalize_player_name(canonical)] = canonical

    # 1. Exact normalized match
    if norm_query in norm_to_canonical:
        return norm_to_canonical[norm_query]

    # 2. Unique surname / trailing-tokens match
    query_tokens = norm_query.split()
    if len(query_tokens) == 1:
        surname_hits = [
            canon
            for norm_name, canon in norm_to_canonical.items()
            if query_tokens[0] in norm_name.split()[1:] or norm_name.split()[-1] == query_tokens[0]
        ]
        if len(surname_hits) == 1:
            return surname_hits[0]
        if len(surname_hits) > 1:
            raise PlayerNotFoundError(
                query=cleaned_query,
                suggestions=sorted(surname_hits)[:5],
                ambiguous=True,
            )

    # 3. Fuzzy matching using RapidFuzz
    choices = list(norm_to_canonical.keys())
    matches = process.extract(
        norm_query,
        choices,
        scorer=fuzz.WRatio,
        limit=5,
    )
    if not matches:
        raise PlayerNotFoundError(query=cleaned_query)

    best_norm, best_score, _ = matches[0]
    second_score = matches[1][1] if len(matches) > 1 else 0.0

    if best_score >= auto_accept_score:
        if (best_score - second_score) >= 6.0 or len(matches) == 1:
            return norm_to_canonical[best_norm]
        close_candidates = [
            norm_to_canonical[m[0]] for m in matches if (best_score - m[1]) < 6.0
        ]
        raise PlayerNotFoundError(
            query=cleaned_query,
            suggestions=close_candidates,
            ambiguous=True,
        )

    suggestions = [
        norm_to_canonical[m[0]] for m in matches if m[1] >= suggestion_cutoff
    ]
    raise PlayerNotFoundError(query=cleaned_query, suggestions=suggestions, ambiguous=False)


def _calibrator_from_artifact(raw: Any) -> OverdispersionCalibrator:
    if isinstance(raw, OverdispersionCalibrator):
        return raw
    if isinstance(raw, dict):
        return OverdispersionCalibrator(
            alpha_by_st_bo={str(k): float(v) for k, v in raw.get("alpha_by_st_bo", {}).items()},
            alpha_by_st={str(k): float(v) for k, v in raw.get("alpha_by_st", {}).items()},
            alpha_by_bo={int(k): float(v) for k, v in raw.get("alpha_by_bo", {}).items()},
            alpha_global=float(raw.get("alpha_global", 0.05)),
            game_rel_std_bo3=float(raw.get("game_rel_std_bo3", GAME_LENGTH_REL_STD_BO3)),
            game_rel_std_bo5=float(raw.get("game_rel_std_bo5", GAME_LENGTH_REL_STD_BO5)),
        )
    return OverdispersionCalibrator(
        alpha_by_st_bo={},
        alpha_by_st={},
        alpha_by_bo={},
        alpha_global=0.05,
        game_rel_std_bo3=GAME_LENGTH_REL_STD_BO3,
        game_rel_std_bo5=GAME_LENGTH_REL_STD_BO5,
    )


def _line_probs_fallback(mu: float, alpha: float | None, line: float) -> tuple[float, float, float]:
    p_over, p_under = negbin_prob_over_under(mu, float(alpha or 0.05), line)
    p_push = max(0.0, 1.0 - p_over - p_under)
    return p_over, p_under, p_push


@dataclass(frozen=True)
class PlayerSidePrediction:
    """Prediction details and calibrated distribution quantiles for one player."""

    query_name: str
    canonical_name: str
    predicted_aces: float
    predicted_ace_rate: float
    expected_svpt: float
    height_cm: float
    hand: str
    surface_type_matches: int
    ace_history_source: str
    svpt_history_source: str
    last_match_on_surface_date: str | None
    days_since_last_match: int | None
    ace_rate_15: float
    ace_rate_5: float
    allowed_rate_15: float
    allowed_rate_5: float
    svpt_15: float
    svpt_5: float
    # V3.0 probabilistic quantiles
    p10: float | None = None
    p25: float | None = None
    p50: float | None = None
    p75: float | None = None
    p90: float | None = None
    samples: np.ndarray | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class MatchPrediction:
    """Full symmetric prediction output with calibrated probabilities for a tennis match."""

    player1: PlayerSidePrediction
    player2: PlayerSidePrediction
    surface: str
    indoor: int
    surface_type: str
    best_of: int
    total_games: float
    total_predicted_aces: float
    reference_date: str
    dataset_max_date: str
    warnings: list[str] = field(default_factory=list)
    # V3.0 probabilistic distribution & H2H summary
    total_p10: float | None = None
    total_p25: float | None = None
    total_p50: float | None = None
    total_p75: float | None = None
    total_p90: float | None = None
    prob_p1_gt_p2: float | None = None
    prob_tie: float | None = None
    prob_p2_gt_p1: float | None = None
    alpha_used: float | None = None
    game_rel_std_used: float | None = None
    svpt_per_game_p1: float | None = None
    svpt_per_game_p2: float | None = None
    model_version: str | None = None
    total_samples: np.ndarray | None = field(default=None, repr=False, compare=False)

    def prob_over_under_p1(self, line: float) -> tuple[float, float, float]:
        """Return (P(Over), P(Under), P(Push)) for player 1 against `line`."""
        if self.player1.samples is not None:
            return line_probs_from_samples(self.player1.samples, float(line))
        return _line_probs_fallback(self.player1.predicted_aces, self.alpha_used, float(line))

    def prob_over_under_p2(self, line: float) -> tuple[float, float, float]:
        """Return (P(Over), P(Under), P(Push)) for player 2 against `line`."""
        if self.player2.samples is not None:
            return line_probs_from_samples(self.player2.samples, float(line))
        return _line_probs_fallback(self.player2.predicted_aces, self.alpha_used, float(line))

    def prob_over_under_total(self, line: float) -> tuple[float, float, float]:
        """Return (P(Over), P(Under), P(Push)) for match total aces against `line`."""
        if self.total_samples is not None:
            return line_probs_from_samples(self.total_samples, float(line))
        return _line_probs_fallback(self.total_predicted_aces, self.alpha_used, float(line))

    def prob_h2h_two_way(self) -> tuple[float, float] | None:
        """Return conditional (P(J1 > J2 | non-tie), P(J2 > J1 | non-tie)) if available."""
        if self.prob_p1_gt_p2 is None or self.prob_p2_gt_p1 is None:
            return None
        non_tie = self.prob_p1_gt_p2 + self.prob_p2_gt_p1
        if non_tie <= 0.0:
            return None
        return float(self.prob_p1_gt_p2 / non_tie), float(self.prob_p2_gt_p1 / non_tie)


def _parse_reference_date(ref_date: date | datetime | str | None, fallback_str: str) -> date:
    if ref_date is None:
        return datetime.strptime(fallback_str, "%Y-%m-%d").date()
    if isinstance(ref_date, datetime):
        return ref_date.date()
    if isinstance(ref_date, date):
        return ref_date
    return pd.to_datetime(ref_date).date()


def _bucket_count(bucket: dict[str, Any] | None, count_key: str) -> int:
    if not bucket:
        return 0
    if count_key in bucket and bucket[count_key] is not None:
        return int(bucket[count_key])
    return int(bucket.get("total_matches", 0))


class OraclePredictor:
    """Loads persisted Oracle artifact (V2 or V3.0) and executes symmetric probabilistic predictions."""

    def __init__(self, artifact: dict[str, Any]) -> None:
        self.model = artifact["model"]
        self.metadata: dict[str, Any] = artifact.get("metadata", {})
        self.height_median: float = float(artifact["height_median"])
        self.feature_names: list[str] = list(artifact.get("feature_names", MODEL_FEATURES))
        self.state: dict[str, Any] = artifact["inference_state"]
        self.players: list[str] = list(self.state.get("players", []))
        self.debut_table: dict[str, Any] = dict(artifact.get("debut_table", {}))
        self.svpt_table: dict[str, Any] = dict(artifact.get("svpt_table", {}))
        self.calibrator: OverdispersionCalibrator = _calibrator_from_artifact(
            artifact.get("overdispersion_calibrator")
        )
        self.model_version: str = str(self.metadata.get("model_version", "oracle_v2_fixed"))

    @classmethod
    def from_artifact(cls, artifact_path: Path | str = MODEL_ARTIFACT_PATH) -> "OraclePredictor":
        path = Path(artifact_path)
        if not path.exists():
            raise FileNotFoundError(
                f"No s'ha trobat el model entrenat a {path}. Executa primer `python -m src.train`."
            )
        artifact = joblib.load(path)
        return cls(artifact)

    def _resolve_player_metrics(
        self,
        player: str,
        surface: str,
        surface_type: str,
    ) -> dict[str, Any]:
        st_bucket = self.state.get("surface_type_stats", {}).get(f"{player}||{surface_type}")
        sf_bucket = self.state.get("surface_stats", {}).get(f"{player}||{surface}")
        any_bucket = self.state.get("any_surface_stats", {}).get(player)
        g_st = self.state.get("global_surface_type", {}).get(surface_type)
        g_sf = self.state.get("global_surface", {}).get(surface)
        g_all = self.state.get("global_all", {})

        def pick(bucket_key: str, global_key: str, const: float) -> tuple[float, str]:
            if st_bucket is not None and st_bucket.get(bucket_key) is not None:
                return float(st_bucket[bucket_key]), "player_surface_type"
            if sf_bucket is not None and sf_bucket.get(bucket_key) is not None:
                return float(sf_bucket[bucket_key]), "player_surface"
            if g_st is not None and g_st.get(global_key) is not None:
                return float(g_st[global_key]), "global_surface_type"
            if g_sf is not None and g_sf.get(global_key) is not None:
                return float(g_sf[global_key]), "global_surface"
            if g_all.get(global_key) is not None:
                return float(g_all[global_key]), "global_all"
            return const, "prior_constant"

        ace_15, ace_src = pick("ace_15", "ace_rate", DEFAULT_GLOBAL_ACE_RATE)
        ace_5, _ = pick("ace_5", "ace_rate", DEFAULT_GLOBAL_ACE_RATE)
        allowed_15, _ = pick("allowed_15", "allowed_rate", DEFAULT_GLOBAL_ACE_RATE)
        allowed_5, _ = pick("allowed_5", "allowed_rate", DEFAULT_GLOBAL_ACE_RATE)
        svpt_15, svpt_src = pick("svpt_15", "svpt", DEFAULT_GLOBAL_SVPT)
        svpt_5, _ = pick("svpt_5", "svpt", DEFAULT_GLOBAL_SVPT)

        g_st_ace = g_st.get("ace_rate") if g_st else None
        g_sf_ace = g_sf.get("ace_rate") if g_sf else None
        g_all_ace = g_all.get("ace_rate")
        g_st_allw = g_st.get("allowed_rate") if g_st else None
        g_all_allw = g_all.get("allowed_rate")
        surf_global_rate = float(
            g_st_ace if g_st_ace is not None else (g_sf_ace if g_sf_ace is not None else DEFAULT_GLOBAL_ACE_RATE)
        )

        # V3 Empirical Bayes shrinkage across surfaces
        ace_15_sh = _shrink_value(
            st_bucket.get("ace_15") if st_bucket else None,
            _bucket_count(st_bucket, "ace_valid_matches"),
            sf_bucket.get("ace_15") if sf_bucket else None,
            _bucket_count(sf_bucket, "ace_valid_matches"),
            any_bucket.get("ace_15") if any_bucket else None,
            _bucket_count(any_bucket, "ace_valid_matches"),
            g_st_ace or g_sf_ace,
            g_all_ace,
            DEFAULT_GLOBAL_ACE_RATE,
            prior_k=4.0,
        )
        ace_5_sh = _shrink_value(
            st_bucket.get("ace_5") if st_bucket else None,
            _bucket_count(st_bucket, "ace_valid_matches"),
            sf_bucket.get("ace_5") if sf_bucket else None,
            _bucket_count(sf_bucket, "ace_valid_matches"),
            any_bucket.get("ace_5") if any_bucket else None,
            _bucket_count(any_bucket, "ace_valid_matches"),
            g_st_ace or g_sf_ace,
            g_all_ace,
            DEFAULT_GLOBAL_ACE_RATE,
            prior_k=2.5,
        )
        allw_15_sh = _shrink_value(
            st_bucket.get("allowed_15") if st_bucket else None,
            _bucket_count(st_bucket, "allowed_valid_matches"),
            sf_bucket.get("allowed_15") if sf_bucket else None,
            _bucket_count(sf_bucket, "allowed_valid_matches"),
            any_bucket.get("allowed_15") if any_bucket else None,
            _bucket_count(any_bucket, "allowed_valid_matches"),
            g_st_allw,
            g_all_allw,
            DEFAULT_GLOBAL_ACE_RATE,
            prior_k=4.0,
        )
        allw_5_sh = _shrink_value(
            st_bucket.get("allowed_5") if st_bucket else None,
            _bucket_count(st_bucket, "allowed_valid_matches"),
            sf_bucket.get("allowed_5") if sf_bucket else None,
            _bucket_count(sf_bucket, "allowed_valid_matches"),
            any_bucket.get("allowed_5") if any_bucket else None,
            _bucket_count(any_bucket, "allowed_valid_matches"),
            g_st_allw,
            g_all_allw,
            DEFAULT_GLOBAL_ACE_RATE,
            prior_k=2.5,
        )

        any_matches = int(any_bucket.get("total_matches", 0)) if any_bucket else 0
        st_matches = int(st_bucket.get("total_matches", 0)) if st_bucket else 0
        any_ace_15 = (
            float(any_bucket["ace_15"])
            if (any_bucket is not None and any_bucket.get("ace_15") is not None)
            else surf_global_rate
        )
        any_allw_15 = (
            float(any_bucket["allowed_15"])
            if (any_bucket is not None and any_bucket.get("allowed_15") is not None)
            else surf_global_rate
        )

        if any_matches == 0 and self.debut_table:
            debut_prior = float(
                self.debut_table.get("by_surf", {}).get(
                    surface_type, self.debut_table.get("global", surf_global_rate)
                )
            )
            ace_15_sh = debut_prior
            ace_5_sh = debut_prior
            any_ace_15 = debut_prior

        bio = self.state.get("player_bio", {}).get(player, {})
        raw_height = bio.get("height")
        height_cm = float(raw_height) if raw_height is not None else float(self.height_median)
        hand = str(bio.get("hand") or "U")

        return {
            "ace_15": ace_15,
            "ace_5": ace_5,
            "allowed_15": allowed_15,
            "allowed_5": allowed_5,
            "ace_15_sh": ace_15_sh,
            "ace_5_sh": ace_5_sh,
            "allowed_15_sh": allw_15_sh,
            "allowed_5_sh": allw_5_sh,
            "any_ace_15": any_ace_15,
            "any_allowed_15": any_allw_15,
            "surf_global_rate": surf_global_rate,
            "svpt_15": svpt_15,
            "svpt_5": svpt_5,
            "ace_source": ace_src,
            "svpt_source": svpt_src,
            "surface_type_matches": st_matches,
            "any_matches": any_matches,
            "last_match_date": st_bucket.get("last_match_date") if st_bucket else None,
            "last_any_date": any_bucket.get("last_match_date") if any_bucket else None,
            "height_cm": height_cm,
            "hand": hand,
        }

    @staticmethod
    def _hand_matchup_code(p_hand: str, o_hand: str) -> int:
        if "U" in {p_hand, o_hand}:
            return 4
        if p_hand == "R" and o_hand == "R":
            return 0
        if p_hand == "R" and o_hand == "L":
            return 1
        if p_hand == "L" and o_hand == "R":
            return 2
        return 3

    def _build_feature_row(
        self,
        p_metrics: dict[str, Any],
        o_metrics: dict[str, Any],
        p_days_surf: int | None,
        p_days_any: int | None,
        o_days_surf: int | None,
        indoor_int: int,
        best_of_int: int,
        surf_enc: int,
    ) -> dict[str, Any]:
        p_hand = p_metrics["hand"]
        o_hand = o_metrics["hand"]
        p_hand_enc = HAND_ENCODING.get(p_hand, HAND_ENCODING["U"])
        o_hand_enc = HAND_ENCODING.get(o_hand, HAND_ENCODING["U"])

        def _days_log(days_val: int | None) -> float:
            if days_val is None or days_val < 0:
                return float(np.log1p(365.0))
            return float(np.log1p(min(float(days_val), 365.0)))

        return {
            # V2 features
            "Proj_Ace_15": (p_metrics["ace_15"] + o_metrics["allowed_15"]) / 2.0,
            "Proj_Ace_5": (p_metrics["ace_5"] + o_metrics["allowed_5"]) / 2.0,
            "P_Svpt_15": p_metrics["svpt_15"],
            "P_Svpt_5": p_metrics["svpt_5"],
            "Player_Height": p_metrics["height_cm"],
            "Opponent_Height": o_metrics["height_cm"],
            "P_Hand_Enc": p_hand_enc,
            "O_Hand_Enc": o_hand_enc,
            "Indoor": indoor_int,
            "Best_of": best_of_int,
            "Surface_Encoded": surf_enc,
            # V3 features
            "Proj_Ace_15_Sh": (p_metrics["ace_15_sh"] + o_metrics["allowed_15_sh"]) / 2.0,
            "Proj_Ace_5_Sh": (p_metrics["ace_5_sh"] + o_metrics["allowed_5_sh"]) / 2.0,
            "P_Ace_Rate_15_Sh": p_metrics["ace_15_sh"],
            "P_Ace_Rate_5_Sh": p_metrics["ace_5_sh"],
            "Opp_Allowed_15_Sh": o_metrics["allowed_15_sh"],
            "Opp_Allowed_5_Sh": o_metrics["allowed_5_sh"],
            "Opp_Ace_Rate_15_Sh": o_metrics["ace_15_sh"],
            "P_Allowed_Rate_15_Sh": p_metrics["allowed_15_sh"],
            "P_Any_Ace_15": p_metrics["any_ace_15"],
            "Opp_Any_Allowed_15": o_metrics["any_allowed_15"],
            "Surface_Global_Ace_Rate": p_metrics["surf_global_rate"],
            "height_diff": p_metrics["height_cm"] - o_metrics["height_cm"],
            "both_lefty": 1 if (p_hand == "L" and o_hand == "L") else 0,
            "hand_matchup": self._hand_matchup_code(p_hand, o_hand),
            "days_since_surface_log": _days_log(p_days_surf),
            "days_since_any_log": _days_log(p_days_any),
            "has_surface_history": 1 if p_metrics["surface_type_matches"] > 0 else 0,
            "has_any_history": 1 if p_metrics["any_matches"] > 0 else 0,
            "surface_matches_log": float(np.log1p(p_metrics["surface_type_matches"])),
            "any_matches_log": float(np.log1p(p_metrics["any_matches"])),
            "opp_days_since_surface_log": _days_log(o_days_surf),
            "opp_has_surface_history": 1 if o_metrics["surface_type_matches"] > 0 else 0,
            "opp_surface_matches_log": float(np.log1p(o_metrics["surface_type_matches"])),
        }

    def predict_match(
        self,
        player1: str,
        player2: str,
        surface: str = "Hard",
        indoor: int | str | bool = 0,
        best_of: int = 3,
        total_games: float = 22.5,
        reference_date: date | datetime | str | None = None,
        svpt_per_game: float | None = None,
        game_rel_std: float | None = None,
        n_sims: int = 20_000,
        seed: int = 42,
    ) -> MatchPrediction:
        """Predict expected aces, ace rates, P25–P75 intervals, and H2H probabilities symmetrically."""
        canon_surface = normalize_surface(surface)
        if canon_surface is None:
            raise InvalidSurfaceError(
                f"Superfície '{surface}' no vàlida. Usa una de: Hard, Clay, Grass."
            )

        indoor_code = normalize_indoor(indoor)
        if indoor_code is None:
            raise InvalidSurfaceError(
                f"Valor d'Indoor '{indoor}' no vàlid. Usa 0 (Outdoor) o 1 (Indoor)."
            )
        indoor_int = 1 if indoor_code == "I" else 0
        surface_type = f"{canon_surface}_{indoor_code}"

        best_of_int = int(best_of)
        if best_of_int not in {3, 5}:
            raise ValueError(f"Format BO='{best_of}' no vàlid. Ha de ser 3 o 5 sets.")

        total_games_val = float(total_games)
        if total_games_val <= 0:
            raise ValueError(f"El total de jocs ({total_games}) ha de ser positiu.")

        canon_p1 = resolve_player_name(player1, self.players)
        canon_p2 = resolve_player_name(player2, self.players)
        if canon_p1 == canon_p2:
            raise ValueError(
                f"Els dos jugadors resolts són el mateix ({canon_p1}). Indica dos oponents diferents."
            )

        m1 = self._resolve_player_metrics(canon_p1, canon_surface, surface_type)
        m2 = self._resolve_player_metrics(canon_p2, canon_surface, surface_type)

        dataset_max_date = str(self.state.get("dataset_max_date", date.today().isoformat()))
        ref_dt = _parse_reference_date(reference_date, dataset_max_date)

        def calc_days(last_str: str | None) -> int | None:
            if not last_str:
                return None
            last_dt = datetime.strptime(last_str, "%Y-%m-%d").date()
            return int((ref_dt - last_dt).days)

        days_p1 = calc_days(m1["last_match_date"])
        days_p2 = calc_days(m2["last_match_date"])
        days_any_p1 = calc_days(m1["last_any_date"])
        days_any_p2 = calc_days(m2["last_any_date"])

        surf_enc = SURFACE_ENCODING[canon_surface]
        row_p1 = self._build_feature_row(m1, m2, days_p1, days_any_p1, days_p2, indoor_int, best_of_int, surf_enc)
        row_p2 = self._build_feature_row(m2, m1, days_p2, days_any_p2, days_p1, indoor_int, best_of_int, surf_enc)

        X_pred = pd.DataFrame([row_p1, row_p2])[self.feature_names]
        rates = self.model.predict(X_pred)
        rate_p1 = float(min(max(rates[0], 0.0), 1.0))
        rate_p2 = float(min(max(rates[1], 0.0), 1.0))

        if svpt_per_game is not None:
            pg1 = float(svpt_per_game)
            pg2 = float(svpt_per_game)
        elif self.svpt_table:
            pg1 = predict_svpt_per_game(self.svpt_table, surface_type, canon_surface, best_of_int, rate_p1)
            pg2 = predict_svpt_per_game(self.svpt_table, surface_type, canon_surface, best_of_int, rate_p2)
        else:
            pg1 = DEFAULT_SVPT_PER_GAME
            pg2 = DEFAULT_SVPT_PER_GAME

        expected_svpt_p1 = (total_games_val / 2.0) * pg1
        expected_svpt_p2 = (total_games_val / 2.0) * pg2
        aces_p1 = rate_p1 * expected_svpt_p1
        aces_p2 = rate_p2 * expected_svpt_p2

        alpha = self.calibrator.get_alpha(surface_type, best_of_int)
        rel_std = (
            float(game_rel_std)
            if game_rel_std is not None
            else self.calibrator.get_game_rel_std(best_of_int)
        )
        sim = simulate_match_aces(
            mu_p1=aces_p1,
            mu_p2=aces_p2,
            alpha=alpha,
            best_of=best_of_int,
            game_rel_std=rel_std,
            n_sims=n_sims,
            seed=seed,
        )
        q1 = sim["p1_quantiles"]
        q2 = sim["p2_quantiles"]
        qt = sim["total_quantiles"]

        warnings: list[str] = []
        source_labels = {
            "player_surface": f"historial global en {canon_surface}",
            "global_surface_type": f"mitjana global ATP en {surface_type}",
            "global_surface": f"mitjana global ATP en {canon_surface}",
            "global_all": "mitjana global ATP",
            "prior_constant": "prior base per defecte",
        }
        for canon_name, metrics in ((canon_p1, m1), (canon_p2, m2)):
            if metrics["surface_type_matches"] == 0:
                fallback_desc = source_labels.get(metrics["ace_source"], metrics["ace_source"])
                warnings.append(
                    f"Sense historial previ de {canon_name} en {surface_type}: "
                    f"s'ha aplicat fallback causal ({fallback_desc})."
                )

        side1 = PlayerSidePrediction(
            query_name=player1.strip(),
            canonical_name=canon_p1,
            predicted_aces=aces_p1,
            predicted_ace_rate=rate_p1,
            expected_svpt=expected_svpt_p1,
            height_cm=m1["height_cm"],
            hand=m1["hand"],
            surface_type_matches=m1["surface_type_matches"],
            ace_history_source=m1["ace_source"],
            svpt_history_source=m1["svpt_source"],
            last_match_on_surface_date=m1["last_match_date"],
            days_since_last_match=days_p1,
            ace_rate_15=m1["ace_15"],
            ace_rate_5=m1["ace_5"],
            allowed_rate_15=m1["allowed_15"],
            allowed_rate_5=m1["allowed_5"],
            svpt_15=m1["svpt_15"],
            svpt_5=m1["svpt_5"],
            p10=q1["p10"],
            p25=q1["p25"],
            p50=q1["p50"],
            p75=q1["p75"],
            p90=q1["p90"],
            samples=sim["x1"],
        )
        side2 = PlayerSidePrediction(
            query_name=player2.strip(),
            canonical_name=canon_p2,
            predicted_aces=aces_p2,
            predicted_ace_rate=rate_p2,
            expected_svpt=expected_svpt_p2,
            height_cm=m2["height_cm"],
            hand=m2["hand"],
            surface_type_matches=m2["surface_type_matches"],
            ace_history_source=m2["ace_source"],
            svpt_history_source=m2["svpt_source"],
            last_match_on_surface_date=m2["last_match_date"],
            days_since_last_match=days_p2,
            ace_rate_15=m2["ace_15"],
            ace_rate_5=m2["ace_5"],
            allowed_rate_15=m2["allowed_15"],
            allowed_rate_5=m2["allowed_5"],
            svpt_15=m2["svpt_15"],
            svpt_5=m2["svpt_5"],
            p10=q2["p10"],
            p25=q2["p25"],
            p50=q2["p50"],
            p75=q2["p75"],
            p90=q2["p90"],
            samples=sim["x2"],
        )

        return MatchPrediction(
            player1=side1,
            player2=side2,
            surface=canon_surface,
            indoor=indoor_int,
            surface_type=surface_type,
            best_of=best_of_int,
            total_games=total_games_val,
            total_predicted_aces=aces_p1 + aces_p2,
            reference_date=ref_dt.isoformat(),
            dataset_max_date=dataset_max_date,
            warnings=warnings,
            total_p10=qt["p10"],
            total_p25=qt["p25"],
            total_p50=qt["p50"],
            total_p75=qt["p75"],
            total_p90=qt["p90"],
            prob_p1_gt_p2=sim["prob_p1_gt_p2"],
            prob_tie=sim["prob_tie"],
            prob_p2_gt_p1=sim["prob_p2_gt_p1"],
            alpha_used=alpha,
            game_rel_std_used=rel_std,
            svpt_per_game_p1=pg1,
            svpt_per_game_p2=pg2,
            model_version=self.model_version,
            total_samples=sim["xtot"],
        )
