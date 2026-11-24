# Baseline reference numbers

Fit on calvings 2021-2023, scored on the 2024 calvings' `eval_snapshot` rows (one snapshot per lactation, picked like the test set): 350,443 rows, 200 herds. MEDAE in each target's own unit, 95% CI by resampling herds in brackets. FPCM is the partner's main score.

## Best baseline per target (models must beat it by at least 10%)

| Target | Best baseline | MEDAE (95% CI) | Bar for models (-10%) |
| --- | --- | --- | --- |
| fpcm (kg/day) | combined_scaled | 3.956 (3.833-4.075) | < 3.560 |
| milk_kg (kg/day) | combined_scaled | 4.338 (4.209-4.458) | < 3.904 |
| fat_pct (percentage points) | combined_scaled | 0.379 (0.367-0.390) | < 0.341 |
| protein_pct (percentage points) | combined_scaled | 0.162 (0.159-0.165) | < 0.146 |

## Calving day vs later snapshots (best baseline per target)

| Target | Calving day | With test days |
| --- | --- | --- |
| fpcm | 4.510 (4.361-4.648) | 3.668 (3.541-3.790) |
| milk_kg | 4.835 (4.660-4.992) | 4.071 (3.950-4.200) |
| fat_pct | 0.371 (0.358-0.383) | 0.384 (0.372-0.395) |
| protein_pct | 0.151 (0.148-0.155) | 0.170 (0.166-0.173) |

All scores: `baseline_scores.csv`.
