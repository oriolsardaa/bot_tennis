"""Training pipeline and artifact persistence for Oracle ATP Aces Prediction (V3.0)."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

from src.backtest import parse_total_games_from_score
from src.calibration import OverdispersionCalibrator
from src.config import (
    ATP_CSV_FILES,
    DATA_DIR,
    GAME_LENGTH_REL_STD_BO3,
    GAME_LENGTH_REL_STD_BO5,
    MIN_SVPT_FOR_EMA,
    MODEL_ARTIFACT_PATH,
    MODEL_FEATURES_V2,
    MODEL_FEATURES_V3,
    MODEL_METADATA_PATH,
    RF_MODEL_PARAMS,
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
MODEL_VERSION = "oracle_v3_xgb"


def _build_regressor(model_type: str, params: dict[str, Any]):
    if model_type == "xgb":
        from xgboost import XGBRegressor

        return XGBRegressor(**params)
    if model_type == "rf":
        return RandomForestRegressor(**params)
    raise ValueError(f"Unsupported model_type='{model_type}'. Expected 'xgb' or 'rf'.")


def train_model_from_matches(
    df_matches,
    model_params: dict[str, Any] | None = None,
    rf_params: dict[str, Any] | None = None,
    features: list[str] | None = None,
    model_type: str | None = None,
    csv_files: Iterable[str] = ATP_CSV_FILES,
    n_oof_splits: int = 3,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train Oracle V3.0 (XGBRegressor + causal V3 features + NegBin calibrator) or V2 RF fallback."""
    prepared = df_matches.copy()
    if "total_games" not in prepared.columns and "score" in prepared.columns:
        prepared["total_games"] = prepared["score"].map(parse_total_games_from_score)
        if "w_SvGms" in prepared.columns and "l_SvGms" in prepared.columns:
            prepared["total_games"] = prepared["total_games"].fillna(
                prepared["w_SvGms"] + prepared["l_SvGms"]
            )

    # Backward compatibility when caller explicitly passes rf_params
    if rf_params is not None and model_type is None:
        resolved_type = "rf"
        params = dict(rf_params)
        feat_names = list(features or MODEL_FEATURES_V2)
        version = "oracle_v2_fixed"
    else:
        resolved_type = (model_type or "xgb").lower()
        default_params = XGB_MODEL_PARAMS if resolved_type == "xgb" else RF_MODEL_PARAMS
        params = dict(default_params if model_params is None else model_params)
        feat_names = list(features or MODEL_FEATURES_V3)
        version = MODEL_VERSION if resolved_type == "xgb" else "oracle_v3_rf"

    feature_result = build_causal_features(prepared)
    df_feat = feature_result.df_features
    if df_feat.empty:
        raise ValueError("Feature DataFrame is empty; cannot train model.")

    # Exclude walkovers/defaults and tiny <20 svpt samples from Ace_Rate target training
    train_mask = (~df_feat["is_walkover_or_def"]) & (df_feat["Svpt_Made"] >= MIN_SVPT_FOR_EMA)
    df_train = df_feat.loc[train_mask].copy()
    if df_train.empty:
        raise ValueError("No valid training rows after filtering incomplete/short matches.")

    height_median = fit_height_median(df_train)
    df_train = impute_heights(df_train, height_median)

    debut_table = fit_debut_prior_table(df_train)
    df_train = apply_debut_prior(df_train, debut_table)

    svpt_table = fit_svpt_per_game_table(df_train)

    # Out-of-fold NegBin overdispersion calibration (grouped by match_id)
    unique_matches = int(df_train["match_id"].nunique())
    if unique_matches >= 3 and len(df_train) >= 20:
        n_splits = min(int(n_oof_splits), unique_matches)
        gkf = GroupKFold(n_splits=n_splits)
        oof_rates = np.zeros(len(df_train), dtype=float)
        for tr_i, va_i in gkf.split(df_train, groups=df_train["match_id"]):
            m_cv = _build_regressor(resolved_type, params)
            m_cv.fit(df_train.iloc[tr_i][feat_names], df_train.iloc[tr_i]["Ace_Rate"])
            oof_rates[va_i] = np.clip(m_cv.predict(df_train.iloc[va_i][feat_names]), 0.0, 1.0)

        comp_mask = (~df_train["is_incomplete"]).to_numpy() & df_train["total_games"].notna().to_numpy()
        df_comp = df_train.loc[comp_mask]
        if len(df_comp) >= 20:
            oof_comp = oof_rates[comp_mask]
            est_svpt = np.array(
                [
                    (float(tg) / 2.0) * predict_svpt_per_game(svpt_table, str(st), str(sf), int(bo), float(r))
                    for tg, st, sf, bo, r in zip(
                        df_comp["total_games"],
                        df_comp["Surface_Type"],
                        df_comp["Surface"],
                        df_comp["Best_of"],
                        oof_comp,
                    )
                ]
            )
            calibrator = OverdispersionCalibrator.fit_from_residuals(
                y_true=df_comp["Aces_Made"].to_numpy(),
                mu_pred=oof_comp * est_svpt,
                surface_types=df_comp["Surface_Type"],
                best_ofs=df_comp["Best_of"],
                game_rel_std_bo3=GAME_LENGTH_REL_STD_BO3,
                game_rel_std_bo5=GAME_LENGTH_REL_STD_BO5,
            )
        else:
            calibrator = OverdispersionCalibrator(
                alpha_by_st_bo={},
                alpha_by_st={},
                alpha_by_bo={},
                alpha_global=0.05,
                game_rel_std_bo3=GAME_LENGTH_REL_STD_BO3,
                game_rel_std_bo5=GAME_LENGTH_REL_STD_BO5,
            )
    else:
        calibrator = OverdispersionCalibrator(
            alpha_by_st_bo={},
            alpha_by_st={},
            alpha_by_bo={},
            alpha_global=0.05,
            game_rel_std_bo3=GAME_LENGTH_REL_STD_BO3,
            game_rel_std_bo5=GAME_LENGTH_REL_STD_BO5,
        )

    model = _build_regressor(resolved_type, params)
    model.fit(df_train[feat_names], df_train["Ace_Rate"])

    calibrator_dict: dict[str, Any] = {
        "alpha_by_st_bo": dict(calibrator.alpha_by_st_bo),
        "alpha_by_st": dict(calibrator.alpha_by_st),
        "alpha_by_bo": {int(k): float(v) for k, v in calibrator.alpha_by_bo.items()},
        "alpha_global": float(calibrator.alpha_global),
        "game_rel_std_bo3": float(calibrator.game_rel_std_bo3),
        "game_rel_std_bo5": float(calibrator.game_rel_std_bo5),
    }

    trained_at = datetime.now(timezone.utc).isoformat()
    metadata: dict[str, Any] = {
        "model_version": version,
        "model_type": resolved_type,
        "trained_at": trained_at,
        "dataset_min_date": feature_result.inference_state["dataset_min_date"],
        "dataset_max_date": feature_result.inference_state["dataset_max_date"],
        "n_matches": int(len(prepared)),
        "n_feature_rows": int(len(df_feat)),
        "n_train_rows": int(len(df_train)),
        "n_players": int(len(feature_result.inference_state["players"])),
        "height_median_train": float(height_median),
        "n_features": int(len(feat_names)),
        "features": list(feat_names),
        "model_params": params,
        "alpha_global": float(calibrator.alpha_global),
        "alpha_by_st_bo": dict(calibrator.alpha_by_st_bo),
        "game_rel_std_bo3": float(calibrator.game_rel_std_bo3),
        "game_rel_std_bo5": float(calibrator.game_rel_std_bo5),
        "csv_files": list(csv_files),
    }

    artifact: dict[str, Any] = {
        "model": model,
        "metadata": metadata,
        "height_median": float(height_median),
        "feature_names": list(feat_names),
        "inference_state": feature_result.inference_state,
        "debut_table": debut_table,
        "svpt_table": svpt_table,
        "overdispersion_calibrator": calibrator_dict,
    }
    return artifact, metadata


def train_and_save(
    data_dir: Path | str = DATA_DIR,
    csv_files: Iterable[str] = ATP_CSV_FILES,
    artifact_path: Path | str = MODEL_ARTIFACT_PATH,
    metadata_path: Path | str = MODEL_METADATA_PATH,
    model_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load CSV data, train Oracle V3.0 XGBRegressor model, and persist artifact + metadata JSON."""
    df_matches = load_raw_matches(data_dir=data_dir, csv_files=csv_files)
    artifact, metadata = train_model_from_matches(
        df_matches=df_matches,
        model_params=model_params,
        csv_files=csv_files,
    )

    out_artifact = Path(artifact_path)
    out_meta = Path(metadata_path)
    out_artifact.parent.mkdir(parents=True, exist_ok=True)
    out_meta.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(artifact, out_artifact, compress=3)
    out_meta.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(
        "Model saved to %s (%s, %d train rows, alpha_global=%.4f, data %s -> %s).",
        out_artifact,
        metadata["model_version"],
        metadata["n_train_rows"],
        metadata["alpha_global"],
        metadata["dataset_min_date"],
        metadata["dataset_max_date"],
    )
    return metadata


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    metadata = train_and_save()
    print(
        f"Entrenament completat ({metadata['model_version']}): "
        f"{metadata['n_train_rows']} files d'entrenament, "
        f"{metadata['n_features']} features, "
        f"alpha_global={metadata['alpha_global']:.4f}, "
        f"dades {metadata['dataset_min_date']} -> {metadata['dataset_max_date']}."
    )


if __name__ == "__main__":
    main()
