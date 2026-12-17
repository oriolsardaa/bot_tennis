"""Fast inference engine with fuzzy/accent-insensitive player matching and hierarchical priors."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Sequence

import joblib
import pandas as pd
from rapidfuzz import fuzz, process

from src.config import (
    DEFAULT_GLOBAL_ACE_RATE,
    DEFAULT_GLOBAL_SVPT,
    DEFAULT_SVPT_PER_GAME,
    HAND_ENCODING,
    MODEL_ARTIFACT_PATH,
    MODEL_FEATURES,
    SURFACE_ENCODING,
)
from src.data_loader import normalize_indoor, normalize_surface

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

    # 2. Unique surname / trailing-tokens match (e.g. "Sinner" -> "Jannik Sinner",
    # while "Cerundolo" detects ambiguity between Francisco & Juan Manuel Cerundolo)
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

    # High-confidence match with clear separation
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


@dataclass(frozen=True)
class PlayerSidePrediction:
    """Prediction details for one player in a matchup."""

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


@dataclass(frozen=True)
class MatchPrediction:
    """Full symmetric prediction output for a tennis match."""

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


def _parse_reference_date(ref_date: date | datetime | str | None, fallback_str: str) -> date:
    if ref_date is None:
        return datetime.strptime(fallback_str, "%Y-%m-%d").date()
    if isinstance(ref_date, datetime):
        return ref_date.date()
    if isinstance(ref_date, date):
        return ref_date
    return pd.to_datetime(ref_date).date()


class OraclePredictor:
    """Loads persisted Oracle artifact and executes fast symmetric match predictions."""

    def __init__(self, artifact: dict[str, Any]) -> None:
        self.model = artifact["model"]
        self.metadata: dict[str, Any] = artifact.get("metadata", {})
        self.height_median: float = float(artifact["height_median"])
        self.feature_names: list[str] = list(artifact.get("feature_names", MODEL_FEATURES))
        self.state: dict[str, Any] = artifact["inference_state"]
        self.players: list[str] = list(self.state.get("players", []))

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

        bio = self.state.get("player_bio", {}).get(player, {})
        raw_height = bio.get("height")
        height_cm = float(raw_height) if raw_height is not None else float(self.height_median)
        hand = str(bio.get("hand") or "U")

        return {
            "ace_15": ace_15,
            "ace_5": ace_5,
            "allowed_15": allowed_15,
            "allowed_5": allowed_5,
            "svpt_15": svpt_15,
            "svpt_5": svpt_5,
            "ace_source": ace_src,
            "svpt_source": svpt_src,
            "surface_type_matches": int(st_bucket.get("total_matches", 0)) if st_bucket else 0,
            "last_match_date": st_bucket.get("last_match_date") if st_bucket else None,
            "height_cm": height_cm,
            "hand": hand,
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
        svpt_per_game: float = DEFAULT_SVPT_PER_GAME,
    ) -> MatchPrediction:
        """Predict expected aces and ace rates symmetrically for both players."""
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

        surf_enc = SURFACE_ENCODING[canon_surface]
        p1_hand_enc = HAND_ENCODING.get(m1["hand"], HAND_ENCODING["U"])
        p2_hand_enc = HAND_ENCODING.get(m2["hand"], HAND_ENCODING["U"])

        row_p1 = {
            "Proj_Ace_15": (m1["ace_15"] + m2["allowed_15"]) / 2.0,
            "Proj_Ace_5": (m1["ace_5"] + m2["allowed_5"]) / 2.0,
            "P_Svpt_15": m1["svpt_15"],
            "P_Svpt_5": m1["svpt_5"],
            "Player_Height": m1["height_cm"],
            "Opponent_Height": m2["height_cm"],
            "P_Hand_Enc": p1_hand_enc,
            "O_Hand_Enc": p2_hand_enc,
            "Indoor": indoor_int,
            "Best_of": best_of_int,
            "Surface_Encoded": surf_enc,
        }
        row_p2 = {
            "Proj_Ace_15": (m2["ace_15"] + m1["allowed_15"]) / 2.0,
            "Proj_Ace_5": (m2["ace_5"] + m1["allowed_5"]) / 2.0,
            "P_Svpt_15": m2["svpt_15"],
            "P_Svpt_5": m2["svpt_5"],
            "Player_Height": m2["height_cm"],
            "Opponent_Height": m1["height_cm"],
            "P_Hand_Enc": p2_hand_enc,
            "O_Hand_Enc": p1_hand_enc,
            "Indoor": indoor_int,
            "Best_of": best_of_int,
            "Surface_Encoded": surf_enc,
        }

        X_pred = pd.DataFrame([row_p1, row_p2])[self.feature_names]
        rates = self.model.predict(X_pred)
        rate_p1 = float(min(max(rates[0], 0.0), 1.0))
        rate_p2 = float(min(max(rates[1], 0.0), 1.0))

        expected_svpt = (total_games_val / 2.0) * float(svpt_per_game)
        aces_p1 = rate_p1 * expected_svpt
        aces_p2 = rate_p2 * expected_svpt

        dataset_max_date = str(self.state.get("dataset_max_date", date.today().isoformat()))
        ref_dt = _parse_reference_date(reference_date, dataset_max_date)

        def calc_days(last_str: str | None) -> int | None:
            if not last_str:
                return None
            last_dt = datetime.strptime(last_str, "%Y-%m-%d").date()
            return int((ref_dt - last_dt).days)

        days_p1 = calc_days(m1["last_match_date"])
        days_p2 = calc_days(m2["last_match_date"])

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
            expected_svpt=expected_svpt,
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
        )
        side2 = PlayerSidePrediction(
            query_name=player2.strip(),
            canonical_name=canon_p2,
            predicted_aces=aces_p2,
            predicted_ace_rate=rate_p2,
            expected_svpt=expected_svpt,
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
        )
