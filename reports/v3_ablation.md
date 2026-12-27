# Bloc 4A — Experiments d'Ablació i Comparativa de Models (V3.0)

Comparativa estrictament incremental sobre els mateixos **34 *folds* walk-forward** (`2024-02-05` → `2026-11-16`, `15.382` files completes / `7.691` partits) i aïllament per `match_id` que [baseline_v2_fixed.md](baseline_v2_fixed.md).

## 1. Taula comparativa global (partits complets)

| Experiment | `Ace_Rate` MAE | `Ace_Rate` RMSE | `Ace_Rate` Biaix | Aces Finals MAE | Aces Finals RMSE | Aces Biaix | Millora MAE `Ace_Rate` vs B0 | Millora MAE Aces vs B0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0: Baseline V2 (RF, 6.2 const) | 0.03517 | 0.04650 | -0.00112 | 2.652 | 3.527 | -0.019 | +0.00% | +0.00% |
| FS1a: B0 + svpt_per_game(Surface_Type) | 0.03517 | 0.04650 | -0.00112 | 2.658 | 3.526 | +0.040 | +0.00% | -0.21% |
| FS1b: B0 + svpt_per_game(Surface_Type, BO) | 0.03517 | 0.04650 | -0.00112 | 2.658 | 3.526 | +0.042 | +0.00% | -0.21% |
| FS1c: B0 + svpt_per_game(Surf, BO) + AceRate slope | 0.03517 | 0.04650 | -0.00112 | 2.656 | 3.524 | -0.015 | +0.00% | -0.12% |
| FS2a: V2 + Transició jugador (RF) | 0.03512 | 0.04624 | +0.00052 | 2.655 | 3.517 | +0.113 | +0.15% | -0.11% |
| FS2b: V2 + Transició jugador i oponent (RF) | 0.03498 | 0.04614 | +0.00008 | 2.643 | 3.507 | +0.078 | +0.54% | +0.35% |
| FS3a: V2 + Mans i height_diff (RF) | 0.03518 | 0.04651 | -0.00111 | 2.658 | 3.527 | -0.015 | -0.02% | -0.22% |
| FS3b: Cross-serve + Fallback shrunk/debut (RF) | 0.03430 | 0.04538 | -0.00054 | 2.585 | 3.422 | +0.026 | +2.47% | +2.56% |
| FS2+FS3: Conjunt complet (RF V2 params) | 0.03430 | 0.04517 | +0.00079 | 2.589 | 3.422 | +0.127 | +2.47% | +2.38% |
| Algo: RandomForest regularitzat (FS2+FS3) | 0.03410 | 0.04499 | +0.00017 | 2.569 | 3.398 | +0.078 | +3.05% | +3.13% |
| Algo: HistGradientBoostingRegressor (FS2+FS3) | 0.03403 | 0.04498 | -0.00009 | 2.569 | 3.403 | +0.055 | +3.25% | +3.13% |
| Algo: XGBRegressor (FS2+FS3) | 0.03395 | 0.04488 | -0.00016 | 2.564 | 3.396 | +0.050 | +3.48% | +3.33% |
| Algo: LGBMRegressor (FS2+FS3) | 0.03402 | 0.04497 | -0.00015 | 2.569 | 3.405 | +0.047 | +3.28% | +3.14% |
| Control: HistGBM sobre features V2 (11 vars) | 0.03505 | 0.04638 | -0.00126 | 2.639 | 3.501 | -0.030 | +0.35% | +0.51% |

## 2. Diagnòstic de punts de servei estimats (`FS1`: `6.2` vs causal per superfície/BO/Ace_Rate)

| Mètode estimació `Svpt_Made` | MAE (punts) | RMSE (punts) | Biaix (punts) |
|---|---:|---:|---:|
| Constant `6.2` | 7.385 | 9.615 | -0.722 |
| Causal `Surface_Type` | 7.399 | 9.537 | +0.159 |
| Causal `(Surface_Type, Best_of)` | 7.405 | 9.542 | +0.191 |
| Causal `(Surface_Type, Best_of)` + ajust `Ace_Rate` | 7.333 | 9.464 | +0.045 |

## 3. Desglossament per superfície i transició de gira (B0 vs Millors models)

### `Ace_Rate` MAE (i Aces MAE) per Superfície
| Model | `Hard_O` Rate (Aces) | `Hard_I` Rate (Aces) | `Clay` Rate (Aces) | `Grass` Rate (Aces) |
|---|---|---|---|---|
| B0: Baseline V2 (RF, 6.2 const) | 0.03676 (2.745) | 0.04150 (2.873) | 0.02841 (2.141) | 0.03974 (3.428) |
| FS1a: B0 + svpt_per_game(Surface_Type) | 0.03676 (2.750) | 0.04150 (2.873) | 0.02841 (2.151) | 0.03974 (3.428) |
| FS1b: B0 + svpt_per_game(Surface_Type, BO) | 0.03676 (2.750) | 0.04150 (2.874) | 0.02841 (2.151) | 0.03974 (3.428) |
| FS1c: B0 + svpt_per_game(Surf, BO) + AceRate slope | 0.03676 (2.752) | 0.04150 (2.869) | 0.02841 (2.149) | 0.03974 (3.415) |
| FS2a: V2 + Transició jugador (RF) | 0.03695 (2.773) | 0.04091 (2.837) | 0.02838 (2.145) | 0.03939 (3.388) |
| FS2b: V2 + Transició jugador i oponent (RF) | 0.03680 (2.760) | 0.04087 (2.829) | 0.02819 (2.129) | 0.03937 (3.382) |
| FS3a: V2 + Mans i height_diff (RF) | 0.03673 (2.752) | 0.04145 (2.869) | 0.02846 (2.152) | 0.03985 (3.428) |
| FS3b: Cross-serve + Fallback shrunk/debut (RF) | 0.03621 (2.707) | 0.03971 (2.733) | 0.02791 (2.107) | 0.03790 (3.253) |
| FS2+FS3: Conjunt complet (RF V2 params) | 0.03628 (2.719) | 0.03967 (2.734) | 0.02788 (2.107) | 0.03776 (3.246) |
| Algo: RandomForest regularitzat (FS2+FS3) | 0.03599 (2.691) | 0.03944 (2.717) | 0.02776 (2.097) | 0.03766 (3.227) |
| Algo: HistGradientBoostingRegressor (FS2+FS3) | 0.03589 (2.690) | 0.03933 (2.715) | 0.02782 (2.103) | 0.03744 (3.216) |
| Algo: XGBRegressor (FS2+FS3) | 0.03579 (2.686) | 0.03945 (2.727) | 0.02769 (2.091) | 0.03727 (3.202) |
| Algo: LGBMRegressor (FS2+FS3) | 0.03588 (2.691) | 0.03949 (2.728) | 0.02779 (2.098) | 0.03724 (3.207) |
| Control: HistGBM sobre features V2 (11 vars) | 0.03662 (2.736) | 0.04129 (2.851) | 0.02845 (2.146) | 0.03933 (3.359) |

### `Ace_Rate` MAE (i Biaix en Aces) per `days_since_last_match_on_surface`
| Model | `<= 14 dies` | `15-60 dies` | `> 60 dies` | `Sense historial` |
|---|---|---|---|---|
| B0: Baseline V2 (RF, 6.2 const) | 0.03439 (+0.033) | 0.03569 (-0.368) | 0.03766 (-0.206) | 0.03973 (+0.586) |
| FS1a: B0 + svpt_per_game(Surface_Type) | 0.03439 (+0.092) | 0.03569 (-0.296) | 0.03766 (-0.159) | 0.03973 (+0.633) |
| FS1b: B0 + svpt_per_game(Surface_Type, BO) | 0.03439 (+0.095) | 0.03569 (-0.292) | 0.03766 (-0.157) | 0.03973 (+0.636) |
| FS1c: B0 + svpt_per_game(Surf, BO) + AceRate slope | 0.03439 (+0.033) | 0.03569 (-0.342) | 0.03766 (-0.206) | 0.03973 (+0.630) |
| FS2a: V2 + Transició jugador (RF) | 0.03431 (+0.149) | 0.03594 (-0.115) | 0.03797 (+0.024) | 0.03797 (+0.315) |
| FS2b: V2 + Transició jugador i oponent (RF) | 0.03418 (+0.112) | 0.03575 (-0.175) | 0.03772 (-0.004) | 0.03844 (+0.371) |
| FS3a: V2 + Mans i height_diff (RF) | 0.03438 (+0.030) | 0.03559 (-0.334) | 0.03780 (-0.200) | 0.03986 (+0.647) |
| FS3b: Cross-serve + Fallback shrunk/debut (RF) | 0.03364 (+0.081) | 0.03476 (-0.294) | 0.03673 (-0.144) | 0.03702 (+0.420) |
| FS2+FS3: Conjunt complet (RF V2 params) | 0.03362 (+0.166) | 0.03490 (-0.180) | 0.03678 (+0.060) | 0.03675 (+0.413) |
| Algo: RandomForest regularitzat (FS2+FS3) | 0.03339 (+0.105) | 0.03476 (-0.173) | 0.03670 (+0.041) | 0.03646 (+0.343) |
| Algo: HistGradientBoostingRegressor (FS2+FS3) | 0.03331 (+0.069) | 0.03447 (-0.142) | 0.03697 (+0.066) | 0.03578 (+0.249) |
| Algo: XGBRegressor (FS2+FS3) | 0.03322 (+0.054) | 0.03458 (-0.113) | 0.03675 (+0.111) | 0.03586 (+0.175) |
| Algo: LGBMRegressor (FS2+FS3) | 0.03328 (+0.051) | 0.03455 (-0.134) | 0.03697 (+0.115) | 0.03588 (+0.188) |
| Control: HistGBM sobre features V2 (11 vars) | 0.03424 (+0.010) | 0.03564 (-0.338) | 0.03769 (-0.198) | 0.03938 (+0.626) |
