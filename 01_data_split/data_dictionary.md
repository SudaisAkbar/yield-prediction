# Data dictionary: train_long.parquet / test_long.parquet (data v2)

One row = one cow snapshot x one future period (1-10) that has not ended at the snapshot.
`test_long.parquet` has the same columns except the reference columns (it has targets).

Roles: **feature** = allowed in models (`src.columns.FEATURES`); **target** = what we predict; **identifier** / **date** / **split** = never features; **reference** = future information for evaluation only, never features.

Missing values are kept as missing (NaN), never filled with 0.

| Column | Provider name | Role | dtype | Missing (all rows) | Missing (calving-day rows) | Meaning |
| --- | --- | --- | --- | --- | --- | --- |
| `id` | `id` | identifier | int64 | 0.0000 | 0.0000 | cow ID |
| `lact_id` | `lact_id` | identifier | int64 | 0.0000 | 0.0000 | id * 100 + parity: the key of one lactation |
| `herd_id` | `herd_id` | identifier | int64 | 0.0000 | 0.0000 | herd ID; also the group of the train/test split |
| `calving_date` | `calving_date` | date | datetime64[us] | 0.0000 | 0.0000 | the start of the lactation, DIM 0 |
| `td_date` | `td_date` | date | datetime64[ns] | 0.1667 | 1.0000 | the date of the test day (NaT on the calving row) |
| `birthday` | `birthday` | date | datetime64[us] | 0.0000 | 0.0000 | date of birth |
| `prev_calving_date` | `prev_calving_date` | date | datetime64[us] | 0.3435 | 0.3377 | the previous calving |
| `drying_off_date` | `drying_off_date` | date | datetime64[us] | 0.3435 | 0.3377 | the dry-off before this calving |
| `calving_year` | `calving_year` | split | int16 | 0.0000 | 0.0000 | year of calving_date: 2021-2024 in train, 2025 in test |
| `eval_snapshot` | `eval_snapshot` | split | bool | 0.0000 | 0.0000 | True on the one snapshot per lactation chosen like the test set (0, 1, 3, 6 or 9 test days observed, 20% each); always True in test |
| `dim` | `dim` | feature | int16 | 0.0000 | 0.0000 | days in milk: td_date - calving_date |
| `is_calving_day` | `is_day0` | feature | int8 | 0.0000 | 0.0000 | 1 on the calving row (a snapshot without test days) |
| `parity` | `parity` | feature | int8 | 0.0000 | 0.0000 | lactation number |
| `breed` | `breed` | feature | category | 0.0000 | 0.0000 | breed (EHF, EPK, ...) |
| `age_at_calving_mo` | `age_at_calving_mo` | feature | int16 | 0.0000 | 0.0000 | age at calving in months |
| `calving_season` | `calving_season` | feature | category | 0.0000 | 0.0000 | season of calving (ordered categorical) |
| `calving_month` | `calving_month` | feature | int8 | 0.0000 | 0.0000 | month of calving |
| `has_prev_lact` | `has_prev_lact` | feature | int8 | 0.0000 | 0.0000 | 1 if a previous lactation exists |
| `prev_calving_interval` | `prev_calving_interval` | feature | float32 | 0.3435 | 0.3377 | days between the two previous calvings |
| `prev_dry_days` | `prev_dry_days` | feature | float32 | 0.3435 | 0.3377 | the dry period before this calving |
| `prev_milk_305` | `prev_milk_305` | feature | float32 | 0.3436 | 0.3378 | the previous lactation's official 305-day milk yield |
| `prev_fat_305` | `prev_fat_305` | feature | float32 | 0.3436 | 0.3378 | the previous lactation's 305-day fat yield |
| `prev_protein_305` | `prev_protein_305` | feature | float32 | 0.3436 | 0.3378 | the previous lactation's 305-day protein yield |
| `prev_peak_milk` | `prev_peak_milk` | feature | float32 | 0.3439 | 0.3382 | the previous lactation's highest test-day yield |
| `lactation_stage` | `lactation_stage` | feature | category | 0.0000 | 0.0000 | DIM bucket: day0/early/peak/mid/late |
| `n_td_observed` | `n_td_observed` | feature | int8 | 0.0000 | 0.0000 | test days so far, including the current one |
| `days_since_last_mpr` | `days_since_last_mpr` | feature | float32 | 0.3300 | 1.0000 | days since the previous test day |
| `td_milk_kg` | `td_milk_kg` | feature | float32 | 0.1667 | 1.0000 | the current test day's milk yield |
| `td_fat_pct` | `td_fat_pct` | feature | float32 | 0.1749 | 1.0000 | the current test day's fat percentage |
| `td_protein_pct` | `td_protein_pct` | feature | float32 | 0.1716 | 1.0000 | the current test day's protein percentage |
| `td_scc` | `td_scc` | feature | float32 | 0.1715 | 1.0000 | the current test day's somatic cell count |
| `cum_milk_to_date` | `cum_milk_to_date` | feature | float32 | 0.1667 | 1.0000 | milk produced from calving to this test day (TIM) |
| `cum_fat_to_date` | `cum_fat_to_date` | feature | float32 | 0.1690 | 1.0000 | fat produced from calving to this test day |
| `cum_protein_to_date` | `cum_protein_to_date` | feature | float32 | 0.1681 | 1.0000 | protein produced from calving to this test day |
| `mean_td_milk_kg` | `mean_td_milk_kg` | feature | float32 | 0.1667 | 1.0000 | the mean of the test days so far |
| `peak_milk_observed` | `peak_milk_observed` | feature | float32 | 0.1667 | 1.0000 | the highest test-day yield so far |
| `dim_at_peak_observed` | `dim_at_peak_observed` | feature | float32 | 0.1667 | 1.0000 | the DIM of that peak |
| `n_inseminations` | `n_inseminations` | feature | int8 | 0.0000 | 0.0000 | inseminations so far in this lactation |
| `herd_avg_milk_305` | `herd_avg_milk_305` | feature | float32 | 0.0041 | 0.0042 | other cows' 305-day yields in the herd, 365 d before calving |
| `herd_avg_fat_pct` | `herd_avg_fat_pct` | feature | float32 | 0.0003 | 0.0003 | the herd's milk-weighted fat %, 365 d before calving |
| `herd_avg_protein_pct` | `herd_avg_protein_pct` | feature | float32 | 0.0003 | 0.0003 | the herd's milk-weighted protein %, 365 d before calving |
| `herd_n_milking_cows` | `herd_n_milking_cows` | feature | int16 | 0.0000 | 0.0000 | the herd's calvings in the 305 days before calving |
| `herd_avg_parity` | `herd_avg_parity` | feature | float32 | 0.0001 | 0.0001 | the mean parity of those calvings (capped at 5) |
| `herd_n_cows_total` | `herd_n_cows_total` | feature | int16 | 0.0000 | 0.0000 | the herd's cows with >= 1 calving at the calving date |
| `spav` | `spav` | feature | float32 | 0.4174 | 0.4115 | relative milk breeding value, latest evaluation before calving |
| `spav_reliability` | `spav_reliability` | feature | float32 | 0.4174 | 0.4115 | the reliability of that breeding value |
| `has_ebv` | `has_ebv` | feature | int8 | 0.0000 | 0.0000 | does the lactation have a breeding value (structural missingness) |
| `period` | `interval` | feature | int8 | 0.0000 | 0.0000 | the number of the interval, 1-10 (the forecast horizon) |
| `dim_start` | `dim_start` | feature | int16 | 0.0000 | 0.0000 | the first day of the interval |
| `dim_end` | `dim_end` | feature | int16 | 0.0000 | 0.0000 | the last day of the interval |
| `days` | `days` | feature | int8 | 0.0000 | 0.0000 | the length of the interval in days (30 or 31) |
| `milk_kg` | `target_milk_kg_day` | target | float64 | 0.0000 | 0.0000 | mean daily milk yield in the period (kg/day) |
| `fat_pct` | `target_fat_pct` | target | float64 | 0.0001 | 0.0002 | milk-weighted fat % in the period (fat kg / milk kg x 100) |
| `protein_pct` | `target_protein_pct` | target | float64 | 0.0001 | 0.0001 | milk-weighted protein % in the period |
| `days_extrapolated` | `days_extrapolated` | reference | int8 | 0.0000 | 0.0000 | the interval's days after the last test day (flat extension) |
| `fat_pct_known` | `fat_pct_known` | reference | bool | 0.0000 | 0.0000 | was the fat % measured by the end of the interval |
| `protein_pct_known` | `protein_pct_known` | reference | bool | 0.0000 | 0.0000 | was the protein % measured by the end of the interval |
| `lactation_status` | `lactation_status` | reference | category | 0.0000 | 0.0000 | finished / ongoing at the end of the data |

Columns dropped from the provider's targets file because they are future information: `cum_milk_kg`, `cum_fat_kg`, `cum_protein_kg`, `interval_end_date`.
