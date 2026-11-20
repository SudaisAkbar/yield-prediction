"""Shared column definitions for the whole team.

Import these lists instead of picking columns by hand, e.g.

    from src.columns import FEATURES, TARGETS
    X, y = df[FEATURES], df[TARGETS]

Rules:
- Never put IDS, DATES or REFERENCE columns into a model.
- REFERENCE columns describe the future (how the target was computed) and are
  only for evaluation filters.
"""

# Identifiers: for joining and grouping only. Never raw features.
# (Data v2: train and test share the same 200 herds, so herd-level features computed from
# earlier lactations are allowed; the raw herd_id number is still not a feature.)
IDS = ["id", "lact_id", "herd_id"]

# Calendar dates: kept for reference and for feature engineering, never raw features.
DATES = ["calving_date", "td_date", "birthday", "prev_calving_date", "drying_off_date"]

# What we predict, per snapshot x future period.
TARGETS = ["milk_kg", "fat_pct", "protein_pct"]

# Known only after the period has ended (from the provider's targets file).
# Useful for evaluation (e.g. how much of a target was extrapolated); NEVER features.
# Train only: the provider's test targets file does not have them.
REFERENCE = ["days_extrapolated", "fat_pct_known", "protein_pct_known", "lactation_status"]

# Split information, added by 01_data_split/build_dataset.py. Never features.
#   calving_year:   2021-2024 in train, 2025 in test (the provider splits by calving year)
#   eval_snapshot:  True on the one snapshot per lactation chosen like the test set's
#                   (0, 1, 3, 6 or 9 test days observed, 20% each). Score on these rows.
SPLIT_INFO = ["calving_year", "eval_snapshot"]

# Categorical features (pandas 'category' dtype with the same categories in train and test).
CATEGORICAL = ["breed", "calving_season", "lactation_stage"]

# Everything a model may use. Known at the snapshot, or known in advance about the period.
FEATURES = [
    # snapshot
    "dim", "is_calving_day",
    # cow
    "parity", "breed", "age_at_calving_mo", "calving_season", "calving_month",
    # previous lactation (missing for first-lactation cows: has_prev_lact = 0)
    "has_prev_lact", "prev_calving_interval", "prev_dry_days", "prev_milk_305",
    "prev_fat_305", "prev_protein_305", "prev_peak_milk",
    # this lactation so far (missing on calving-day rows: is_calving_day = 1)
    "lactation_stage", "n_td_observed", "days_since_last_mpr", "td_milk_kg", "td_fat_pct",
    "td_protein_pct", "td_scc", "cum_milk_to_date", "cum_fat_to_date", "cum_protein_to_date",
    "mean_td_milk_kg", "peak_milk_observed", "dim_at_peak_observed", "n_inseminations",
    # herd (computed by the provider on national data, 365 days before calving)
    "herd_avg_milk_305", "herd_avg_fat_pct", "herd_avg_protein_pct", "herd_n_milking_cows",
    "herd_avg_parity", "herd_n_cows_total",
    # genetics (missing for most cows: has_ebv = 0)
    "spav", "spav_reliability", "has_ebv",
    # the future period being predicted (the forecast horizon)
    "period", "dim_start", "dim_end", "days",
]

# Provider name -> team name. Only these columns are renamed.
RENAMES = {
    "is_day0": "is_calving_day",
    "interval": "period",
    "target_milk_kg_day": "milk_kg",
    "target_fat_pct": "fat_pct",
    "target_protein_pct": "protein_pct",
}

# Team name -> name required in the submission file (sample_submission.csv).
SUBMISSION_NAMES = {
    "period": "interval",
    "milk_kg": "target_milk_kg_day",
    "fat_pct": "target_fat_pct",
    "protein_pct": "target_protein_pct",
}

# Provider columns dropped from the team table because they are future
# information that duplicates the targets.
DROPPED_LEAKS = ["cum_milk_kg", "cum_fat_kg", "cum_protein_kg", "interval_end_date"]

assert not set(FEATURES) & set(IDS + DATES + TARGETS + REFERENCE + DROPPED_LEAKS + SPLIT_INFO)
