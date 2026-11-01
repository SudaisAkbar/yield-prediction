# Data checks

39 checks: 0 FAIL, 1 WARN.

| Status | Check | Detail |
| --- | --- | --- |
| PASS | train_features rows = README | 1,254,277 |
| PASS | train_targets rows = README | 1,280,120 |
| PASS | test_features rows = README | 72,064 |
| PASS | train herds = 199 | 199 |
| PASS | test herds = 50 | 50 |
| PASS | no herd in both train and test | 0 shared herds |
| PASS | each herd in exactly one fold | 0 duplicates |
| PASS | every train herd has a fold | 0 herds without fold |
| PASS | no test herd in the folds |  |
| PASS | each lactation in exactly one fold |  |
| PASS | (lact_id, dim) unique in train_features | 0 duplicates |
| PASS | every train lactation has 10 target rows | 0 lactations differ |
| PASS | every feature lactation has targets |  |
| PASS | train_long: every period ends after the snapshot |  |
| PASS | train_long: no duplicate (lact_id, dim, period) |  |
| PASS | train_long: every snapshot kept (has at least one future period) | 1,254,277 of 1,254,277 |
| PASS | train_long: row count = snapshot x not-ended periods | 7,677,097 vs 7,677,097 |
| PASS | train_long: no leak columns |  |
| PASS | same (snapshot, period) rows as provider's train.csv.gz | 0 only in ours, 0 only in csv, 7,677,097 in csv |
| PASS | milk_kg values equal to train.csv.gz | max abs diff 7.11e-15, same missing pattern: True |
| PASS | fat_pct values equal to train.csv.gz | max abs diff 1.78e-15, same missing pattern: True |
| PASS | protein_pct values equal to train.csv.gz | max abs diff 8.88e-16, same missing pattern: True |
| WARN | missing shares match provider's columns.csv (+/-0.005); our data_dictionary.md uses shares computed from the files | prev_peak_milk (off by 0.098), days_since_last_mpr (off by 0.013), herd_avg_milk_305 (off by 0.111), herd_avg_fat_pct (off by 0.008), herd_avg_protein_pct (off by 0.008), spav (off by 0.052), spav_reliability (off by 0.052) |
| PASS | train and test have similar missing shares (+/-0.02) |  |
| PASS | targets: no missing milk | 0 |
| PASS | targets: missing fat/protein rare | fat 476, protein 362 rows |
| PASS | calving-day rows have no test-day values |  |
| PASS | has_prev_lact = 0 means prev_milk_305 missing |  |
| PASS | has_ebv = 0 means spav missing |  |
| PASS | first-lactation cows have no previous lactation | 0.0000 of rows |
| PASS | older cows usually have a previous lactation | 0.0000 of rows are parity >= 2 without previous lactation |
| PASS | n_inseminations is 0 on calving day (else it may count future inseminations) | 0.0000 of calving-day rows have > 0 |
| PASS | all FEATURES present in train and test |  |
| PASS | FEATURES exclude IDs, dates, targets, reference |  |
| PASS | same dtypes in train and test for every feature |  |
| PASS | same categories in train and test |  |
| PASS | test_long rows = sample_submission rows | 0 differ; 102,319 rows |
| PASS | test_long: every period ends after the snapshot |  |
| PASS | sample_submission periods = not-ended periods at the last test row | 1.0000 of lactations agree |

## Facts for the team

- Test rows per lactation: min 1, median 4, max 10
- Calving-day share of snapshots: train 0.102, test 0.200

Days in milk at the snapshot (quantiles):

| index | train snapshots | test snapshots |
| --- | --- | --- |
| q0 | 0 | 0 |
| q10 | 0 | 0 |
| q25 | 49 | 12 |
| q50 | 127 | 82 |
| q75 | 210 | 184 |
| q90 | 263 | 265 |
| q100 | 304 | 304 |

Targets in train_long:

| index | count | mean | std | min | 1% | 50% | 99% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| milk_kg | 7677097.0 | 35.39 | 10.26 | 0.0 | 12.06 | 35.06 | 60.62 | 92.9 |
| fat_pct | 7676621.0 | 4.01 | 0.74 | 1.5 | 2.38 | 3.96 | 6.08 | 9.0 |
| protein_pct | 7676735.0 | 3.49 | 0.34 | 1.07 | 2.78 | 3.47 | 4.39 | 6.94 |

Snapshots by parity (4 = 4+) and has_prev_lact:

| index | 0 | 1 |
| --- | --- | --- |
| 1 | 438264 | 0 |
| 2 | 0 | 346476 |
| 3 | 0 | 231480 |
| 4+ | 0 | 238057 |

Folds:

| fold | herds | lactations | rows | first_lact_share | mean_milk |
| --- | --- | --- | --- | --- | --- |
| 0 | 40 | 25605 | 1539538 | 0.37 | 35.41 |
| 1 | 40 | 25605 | 1537125 | 0.326 | 35.87 |
| 2 | 40 | 25604 | 1525972 | 0.339 | 34.48 |
| 3 | 39 | 25595 | 1543952 | 0.336 | 36.81 |
| 4 | 40 | 25603 | 1530510 | 0.354 | 34.36 |

