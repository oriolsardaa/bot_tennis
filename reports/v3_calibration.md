# Bloc 4B — Calibració de Probabilitats (Poisson vs Binomial Negativa)

Avaluació *out-of-sample* sobre els **34 *folds* walk-forward** de `XGBRegressor` (V3) amb dispersió `alpha` ajustada estrictament per CV interna dins del conjunt `train` de cada *fold*.

- **Mostra individual avaluada:** 15382 files × 3 línies sintètiques (`center`, `low`, `high`) = 46146 avaluacions.
- **Mostra global / H2H:** 7691 partits complets.
- **Dispersió mitjana `alpha` NegBin:** `0.0893` (`r = 1/alpha ≈ 11.2`).

## 1. Brier Score i Log-Loss (menor = millor calibració)

| Mercat / Línia | Poisson Brier | NegBin Brier | Poisson Log-Loss | NegBin Log-Loss | NegBin+GameUnc Brier |
|---|---:|---:|---:|---:|---:|
| Individual `floor(mu)+0.5` | 0.24588 | **0.24486** | 0.68482 | **0.68275** | 0.24482 |
| Individual `mu - 2` | 0.20673 | **0.20161** | 0.60686 | **0.59138** | 0.20145 |
| Individual `mu + 2` | 0.17387 | **0.17268** | 0.52947 | **0.52572** | 0.17280 |
| **Individual (totes 3 línies)** | 0.20883 | **0.20638** | 0.60705 | **0.59995** | 0.20636 |
| Global Total `floor(mu1+mu2)+0.5` | 0.24806 | **0.24745** | 0.68926 | **0.68804** | 0.24721 |
| H2H 2-way `P(J1 > J2)` | 0.17641 | **0.17526** | 0.53172 | **0.52350** | 0.17517 |

## 2. Corba de calibració real vs predita (totes les línies individuals)

| Tram `P_pred` | N | `P_pred` Mitjana | Freqüència Real (`NegBin`) | Freqüència Real (`Poisson`) |
|---|---:|---:|---:|---:|
| 0.00–0.20 | 5239 | 0.148 | **0.153** | 0.176 |
| 0.20–0.35 | 10034 | 0.265 | **0.268** | 0.286 |
| 0.35–0.45 | 7249 | 0.415 | **0.405** | 0.400 |
| 0.45–0.55 | 8168 | 0.486 | **0.468** | 0.458 |
| 0.55–0.65 | 3013 | 0.614 | **0.617** | 0.522 |
| 0.65–0.80 | 8872 | 0.721 | **0.697** | 0.665 |
| 0.80–1.00 | 3571 | 0.854 | **0.816** | 0.777 |
