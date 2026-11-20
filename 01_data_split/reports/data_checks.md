# Data checks (data v2)

49 checks: 0 FAIL, 3 WARN.

| Status | Check | Detail |
| --- | --- | --- |
| PASS | train_features_v2 rows = 1,987,464 | 1,987,464 |
| PASS | train_targets_v2 rows = 2,021,500 | 2,021,500 |
| PASS | test_features_v2 rows = 199,263 | 199,263 |
| PASS | test_targets_v2 rows = 284,743 | 284,743 |
| PASS | train calvings are 2021-2024 | [2021, 2022, 2023, 2024] |
| PASS | test calvings are 2025 | [2025] |
| PASS | no lactation in both train and test |  |
| PASS | test: no cow has a later lactation in train | 0 cows |
| PASS | valid (2024): no cow has a later lactation in train (< 2024) | 0 cows |
| PASS | lact_id = id * 100 + parity |  |
| PASS | train and test share herds and cows (expected in v2: split by year, not by herd) | 200 herds, 27,478 cows in both |
| PASS | (lact_id, dim) unique in train_features | 0 duplicates |
| PASS | every train lactation has 10 target rows | 0 lactations differ |
| PASS | every feature lactation has targets |  |
| PASS | train_long: every period ends after the snapshot |  |
| PASS | train_long: no duplicate (lact_id, dim, period) |  |
| PASS | train_long: every snapshot kept (has at least one future period) | 1,987,464 of 1,987,464 |
| PASS | train_long: row count = snapshot x not-ended periods | 12,128,280 vs 12,128,280 |
| PASS | no leak columns |  |
| PASS | calving_year matches calving_date |  |
| PASS | same (snapshot, period) rows as provider's train_v2.csv.gz | 0 only in ours, 0 only in csv, 12,128,280 in csv |
| PASS | milk_kg values equal to train_v2.csv.gz | max abs diff 0.00e+00, same missing pattern: True |
| PASS | fat_pct values equal to train_v2.csv.gz | max abs diff 0.00e+00, same missing pattern: True |
| PASS | protein_pct values equal to train_v2.csv.gz | max abs diff 0.00e+00, same missing pattern: True |
| WARN | missing shares match provider's columns.csv (+/-0.005); our data_dictionary.md uses shares computed from the files | prev_calving_interval (off by 0.006), prev_dry_days (off by 0.006), prev_milk_305 (off by 0.006), prev_fat_305 (off by 0.006), prev_protein_305 (off by 0.006), prev_peak_milk (off by 0.100), days_since_last_mpr (off by 0.012), herd_avg_milk_305 (off by 0.109), herd_avg_fat_pct (off by 0.008), herd_avg_protein_pct (off by 0.008), spav (off by 0.359), spav_reliability (off by 0.359), prev_calving_date (off by 0.006), drying_off_date (off by 0.006) |
| WARN | train and test have similar missing shares (+/-0.02) | spav (0.054) |
| PASS | train_long: no missing milk | 0 |
| PASS | train_long: missing fat/protein rare | fat 1,095, protein 849 rows |
| PASS | test_long: no missing milk | 0 |
| PASS | test_long: missing fat/protein rare | fat 18, protein 18 rows |
| PASS | calving-day rows have no test-day values |  |
| PASS | has_prev_lact = 0 means prev_milk_305 missing |  |
| PASS | has_ebv = 0 means spav missing |  |
| PASS | first-lactation cows have no previous lactation | 0.0000 of rows |
| PASS | older cows usually have a previous lactation | 0.0000 of rows are parity >= 2 without previous lactation |
| PASS | n_inseminations is 0 on calving day (else it may count future inseminations) | 0.0000 of calving-day rows have > 0 |
| PASS | all FEATURES present in train and test |  |
| PASS | FEATURES exclude IDs, dates, split info, targets, reference |  |
| PASS | same dtypes in train and test for every feature and target |  |
| PASS | same categories in train and test |  |
| PASS | test_long rows = test_targets_v2 rows | 0 differ; 284,743 rows |
| PASS | test_long: every period ends after the snapshot |  |
| PASS | test snapshot = last row of each truncated test lactation |  |
| WARN | provider's observed_test_days = n_td_observed at the test snapshot | 0.9972 of lactations agree |
| PASS | test periods = not-ended periods at the snapshot | 1.0000 of lactations agree |
| PASS | eval_snapshot: at most one snapshot per lactation |  |
| PASS | eval_snapshot: covers almost every lactation (>= 99%) | 1.0000 |
| PASS | eval_snapshot: only at 0, 1, 3, 6 or 9 observed test days |  |
| PASS | eval_snapshot: each stratum 20% (+/-0.01) in every year |  |

## Facts for the team

- Calving-day share of snapshots: all train snapshots 0.102; eval snapshots 0.200; test 0.200
- Future periods per lactation: eval snapshots 6.80, test 6.85

Days in milk at the snapshot (quantiles):

| index | all train snapshots | eval snapshots | test snapshots |
| --- | --- | --- | --- |
| q0 | 0 | 0 | 0 |
| q10 | 0 | 0 | 0 |
| q25 | 50 | 12 | 12 |
| q50 | 128 | 82 | 80 |
| q75 | 211 | 185 | 181 |
| q90 | 263 | 265 | 262 |
| q100 | 304 | 304 | 304 |

Eval snapshots: share of lactations per stratum (observed test days) and calving year:

| calving_year | 0 | 1 | 3 | 6 | 9 |
| --- | --- | --- | --- | --- | --- |
| 2021 | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 |
| 2022 | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 |
| 2023 | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 |
| 2024 | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 |

Targets:

| level_0 | level_1 | count | mean | std | min | 50% | max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train_long | milk_kg | 12128280.0 | 34.25 | 10.1 | 0.0 | 33.83 | 96.8 |
| train_long | fat_pct | 12127185.0 | 3.98 | 0.73 | 1.5 | 3.94 | 9.0 |
| train_long | protein_pct | 12127431.0 | 3.48 | 0.34 | 1.06 | 3.46 | 6.81 |
| test_long | milk_kg | 284743.0 | 36.58 | 10.88 | 0.0 | 36.12 | 88.9 |
| test_long | fat_pct | 284725.0 | 4.09 | 0.76 | 1.51 | 4.05 | 8.89 |
| test_long | protein_pct | 284725.0 | 3.47 | 0.35 | 1.07 | 3.45 | 6.94 |

Training data by calving year:

| calving_year | herds | lactations | rows | first_lact_share | mean_milk |
| --- | --- | --- | --- | --- | --- |
| 2021 | 194 | 49289 | 2960348 | 0.34 | 32.36 |
| 2022 | 195 | 50105 | 3005931 | 0.349 | 33.24 |
| 2023 | 199 | 51212 | 3073256 | 0.34 | 35.12 |
| 2024 | 200 | 51544 | 3088745 | 0.345 | 36.18 |

