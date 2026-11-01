# Build report

- train_features: 1,254,277 rows, 128,012 lactations, 199 herds
- train_targets: 1,280,120 rows, 128,012 lactations
- test_features: 72,064 rows, 15,041 lactations, 50 herds
- sample_submission: 102,319 rows, 15,041 lactations
- folds.csv: 199 herds in 5 folds (seed 42)
- train_long: 7,677,097 rows x 56 columns
- test_long: 102,319 rows x 49 columns

## Folds

| fold | herds | lactations | snapshots | rows |
| --- | --- | --- | --- | --- |
| 0 | 40 | 25605 | 251774 | 1539538 |
| 1 | 40 | 25605 | 251545 | 1537125 |
| 2 | 40 | 25604 | 248156 | 1525972 |
| 3 | 39 | 25595 | 251899 | 1543952 |
| 4 | 40 | 25603 | 250903 | 1530510 |
