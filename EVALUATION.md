# Final evaluation summary — AgriLanka v5

Model selection used chronological cross-validation, not holdout results. All MAE and RMSE values are LKR/kg; MAPE is %. Report-day targets only.

| Vegetable | Horizon | Selected model | CV MAE | Retrospective MAE | Baseline MAE | RMSE | MAPE | New period MAE | New baseline MAE |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Tomato | 1d | Gradient Boosting | 35.09 | 35.36 | 35.91 | 52.82 | 14.82 | 69.41 | 73.53 |
| Carrot | 1d | Gradient Boosting | 54.46 | 34.86 | 35.21 | 46.29 | 14.16 | 48.63 | 46.47 |
| Beans | 1d | Random Forest | 62.11 | 52.28 | 55.55 | 67.88 | 16.16 | 92.57 | 90.59 |
| Cabbage | 1d | Gradient Boosting | 26.12 | 20.93 | 21.18 | 28.11 | 14.43 | 35.89 | 36.47 |
| Brinjal | 1d | Random Forest | 39.14 | 36.71 | 38.14 | 48.18 | 16.06 | 46.55 | 42.94 |
| Tomato | 7d | Gradient Boosting | 69.92 | 72.32 | 69.54 | 97.48 | 32.58 | 146.93 | 154.29 |
| Carrot | 7d | Gradient Boosting | 86.16 | 52.78 | 54.37 | 72.00 | 19.66 | 57.59 | 47.50 |
| Beans | 7d | Gradient Boosting | 99.00 | 72.67 | 78.65 | 89.23 | 22.23 | 164.72 | 176.43 |
| Cabbage | 7d | Baseline | 40.16 | 35.67 | 35.67 | 47.93 | 23.29 | 92.50 | 92.50 |
| Brinjal | 7d | Gradient Boosting | 63.99 | 49.16 | 53.08 | 64.56 | 22.17 | 66.40 | 75.36 |

## Interpretation

Retrospective holdout: selected models beat persistence in eight of ten cases, tie once and underperform once. New observations: five beat persistence, one ties, and four underperform. The small new-data sample and market volatility limit conclusions.

Mean of the five vegetable MAEs (not pooled across horizons):

| Horizon | Retrospective selected | Retrospective baseline | New selected | New baseline |
|---|---:|---:|---:|---:|
| 1d | 36.03 | 37.20 | 58.61 | 58.00 |
| 7d | 56.52 | 58.26 | 105.63 | 109.21 |

The newest period is not proof of superior future accuracy. Continue collecting actual reports, keep the persistence baseline, and assess performance prospectively. The historical test periods were used in previous experiments; they cannot be claimed as fully unseen. The new observations are evaluated before production refit.
