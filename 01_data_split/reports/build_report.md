# Build report (data v2)

- train_features_v2: 1,987,464 rows, 202,150 lactations, 200 herds; lactations by calving year: 2021: 49,289, 2022: 50,105, 2023: 51,212, 2024: 51,544
- test_features_v2: 199,263 rows, 41,540 lactations, 200 herds; lactations by calving year: 2025: 41,540
- train_targets_v2: 2,021,500 rows, 202,150 lactations
- test_targets_v2: 284,743 rows, 41,540 lactations
- train_long: 12,128,280 rows x 58 columns
- test_long: 284,743 rows x 54 columns

## By calving year

Default split (`load_train()`): train = 2021-2023, valid = 2024. Test = 2025.

| calving_year | lactations | herds | rows | eval_lactations | eval_rows | table |
| --- | --- | --- | --- | --- | --- | --- |
| 2021 | 49289 | 194 | 2960348 | 49285 | 335027 | train_long |
| 2022 | 50105 | 195 | 3005931 | 50105 | 340586 | train_long |
| 2023 | 51212 | 199 | 3073256 | 51210 | 348805 | train_long |
| 2024 | 51544 | 200 | 3088745 | 51540 | 350443 | train_long |
| 2025 | 41540 | 200 | 284743 | 41540 | 284743 | test_long |
