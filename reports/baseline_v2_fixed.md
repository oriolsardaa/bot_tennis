# Baseline V2.0 (Corregida) — Backtesting Cronològic Walk-Forward

Validació estrictament cronològica amb finestra expansiva mensual (entrenament inicial dels primers 12 mesos actius i avaluació *out-of-sample* mensual dels mesos següents).

- **Període *out-of-sample*:** `2024-02-05` → `2026-11-16` (34 *folds* mensuals)
- **Aïllament:** tall estricte per `match_id` (cap partit partit entre train i test) i `Date < cutoff`
- **Preprocessat dins de cada *fold*:** EMAs causals `t-1`, priors jeràrquics causals i `height_median` ajustats exclusivament amb dades anteriors al tall.
- **Mostra principal:** partits complets (`is_incomplete == False`: **15382** files / **7691** partits); total incloent retirades/curts: **15892** files / **7946** partits.

---

## 1. Error del model sobre `Ace_Rate` (RF vs línies base ingènues)

| Segment | Files (Partits) | RF MAE | RF RMSE | RF Biaix | Baseline `P_Ace_Rate_15` MAE | Baseline `Proj_Ace_15` MAE |
|---|---:|---:|---:|---:|---:|---:|
| **Global (complets)** | 15382 (7691) | 0.03516 | 0.04648 | -0.00111 | 0.03755 | 0.03617 |
| Incloent `RET` / curts | 15892 (7946) | 0.03556 | 0.04732 | -0.00113 | 0.03792 | 0.03662 |

### Diagnòstic de valor del Random Forest vs heurístiques:
- `Oracle V2 RF` obté un MAE en `Ace_Rate` de **0.03516** (3.516 pp).
- Comparat amb predir directament `P_Ace_Rate_15` (MAE **0.03755**), el model redueix l'error en **+6.37%**.
- Comparat amb `Proj_Ace_15 = (P_Ace_15 + Opp_Allowed_15)/2` (MAE **0.03617**), el RF aporta una diferència de **+2.81%**.

---

## 2. Error en Aces finals: Punts reals (`Svpt_Made`) vs Constant `6.2` (`TotalJocs/2 * 6.2`)

| Segment | Files | RF+RealSvpt MAE | RF+RealSvpt RMSE | RF+RealSvpt Biaix | RF+`6.2` MAE | RF+`6.2` RMSE | RF+`6.2` Biaix | `P15`+`6.2` MAE | `Proj15`+`6.2` MAE | Biaix `Svpt(6.2)` (pts/joc empíric) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Global (complets)** | 15382 | 2.727 | 3.628 | -0.014 | 2.651 | 3.527 | -0.019 | 2.850 | 2.713 | -0.72 (6.25) |
| Incloent `RET` / curts | 15892 | 2.710 | 3.612 | -0.008 | 2.634 | 3.510 | -0.015 | 2.830 | 2.697 | -0.74 (6.25) |

- **Descomposició de l'error:** en partits complets, el model RF amb punts de servei reals té un MAE de **2.727 aces**; en substituir els punts reals per `(TotalJocs / 2) * 6.2`, el MAE passa a **2.651 aces** (diferència de **-0.075 aces**; l'ús de `TotalJocs` suavitzat redueix lleugerament la variància respecte als punts individuals reals, tot i introduir biaix sistemàtic per superfície).
- La ràtio empírica real mitjana és **6.25 punts de servei per joc** (vs `6.20` utilitzat pel bot actual; Clay arriba a `6.34` amb biaix `-1.89` punts, mentre Hard_I és `6.16`).

---

## 3. Desglossament per superfície i format (`BO3` vs `BO5`, partits complets)

### Per superfície / condició (`Ace_Rate`)
| Superfície | Files (Partits) | RF MAE | RF RMSE | RF Biaix | Baseline `P_Ace_15` MAE | Baseline `Proj_15` MAE |
|---|---:|---:|---:|---:|---:|---:|
| Hard_O | 6464 (3232) | 0.03676 | 0.04806 | -0.00105 | 0.03971 | 0.03818 |
| Hard_I | 2282 (1141) | 0.04146 | 0.05385 | -0.00192 | 0.04444 | 0.04217 |
| Clay | 4856 (2428) | 0.02838 | 0.03795 | -0.00104 | 0.02984 | 0.02883 |
| Grass | 1780 (890) | 0.03971 | 0.05134 | -0.00051 | 0.04188 | 0.04123 |

### Per superfície / condició (Aces finals)
| Superfície | Files | RF+RealSvpt MAE | RF+RealSvpt RMSE | RF+RealSvpt Biaix | RF+`6.2` MAE | RF+`6.2` RMSE | RF+`6.2` Biaix | `P15`+`6.2` MAE | `Proj15`+`6.2` MAE | Biaix `Svpt(6.2)` (pts/joc empíric) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard_O | 6464 | 2.836 | 3.707 | -0.000 | 2.746 | 3.586 | -0.009 | 2.979 | 2.842 | -0.52 (6.23) |
| Hard_I | 2282 | 2.938 | 3.830 | -0.044 | 2.869 | 3.726 | +0.039 | 3.099 | 2.893 | +0.48 (6.16) |
| Clay | 4856 | 2.183 | 2.937 | -0.058 | 2.139 | 2.888 | -0.134 | 2.259 | 2.160 | -1.89 (6.34) |
| Grass | 1780 | 3.542 | 4.641 | +0.099 | 3.426 | 4.498 | +0.184 | 3.680 | 3.518 | +0.19 (6.17) |

### Per format (`BO3` vs `BO5`, Aces finals)
| Format | Files | RF+RealSvpt MAE | RF+RealSvpt RMSE | RF+RealSvpt Biaix | RF+`6.2` MAE | RF+`6.2` RMSE | RF+`6.2` Biaix | `P15`+`6.2` MAE | `Proj15`+`6.2` MAE | Biaix `Svpt(6.2)` (pts/joc empíric) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BO3 | 12698 | 2.558 | 3.383 | -0.028 | 2.493 | 3.298 | -0.032 | 2.655 | 2.548 | -0.67 (6.25) |
| BO5 | 2684 | 3.525 | 4.616 | +0.054 | 3.401 | 4.453 | +0.044 | 3.777 | 3.493 | -0.97 (6.24) |

---

## 4. Impacte de la transició de gira (`days_since_last_match_on_surface`)

| Antiguitat a la superfície | Files (Partits) | RF `Ace_Rate` MAE | RF `Ace_Rate` Biaix | Baseline `Proj15` MAE | RF+`6.2` Aces MAE | RF+`6.2` Biaix |
|---|---:|---:|---:|---:|---:|---:|
| <= 14 dies | 11179 (6390) | 0.03437 | -0.00059 | 0.03531 | 2.610 | +0.033 |
| 15-60 dies | 1471 (1183) | 0.03569 | -0.00451 | 0.03613 | 2.757 | -0.368 |
| > 60 dies | 2167 (1695) | 0.03765 | -0.00423 | 0.03886 | 2.719 | -0.205 |
| Sense historial | 565 (509) | 0.03969 | +0.00926 | 0.04312 | 2.933 | +0.579 |
