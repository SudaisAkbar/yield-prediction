# Baseline reference numbers

Out-of-fold scores (5 herd folds) on the test-matched set: one snapshot per lactation, matched to the test set's days in milk. Data: 7,677,097 rows, 199 herds. MEDAE in each target's own unit; 95% CI by resampling herds.

## Best baseline per target (to beat by at least 10%)

| Target | Best baseline | MEDAE | Target for models (-10%) |
| --- | --- | --- | --- |
| milk_kg (kg/day) | combined_scaled | 4.461 (95% CI 4.353-4.565) | < 4.015 |
| fat_pct (percentage points) | combined_scaled | 0.390 (95% CI 0.380-0.400) | < 0.351 |
| protein_pct (percentage points) | combined_scaled | 0.170 (95% CI 0.168-0.174) | < 0.153 |

## Milk reference numbers for the project plan

Best milk baseline: `combined_scaled`.

| Snapshot | Milk MEDAE (kg/day) |
| --- | --- |
| calving day (no test days yet) | 4.966 (95% CI 4.803-5.130) |
| with test days | 4.170 (95% CI 4.052-4.292) |
| all | 4.461 (95% CI 4.353-4.565) |

All scores: `baseline_scores.csv`.
