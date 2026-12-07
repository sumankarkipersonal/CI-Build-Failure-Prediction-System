"""
test_data.py  -  COM774 CW2: data validation tests (run with pytest)

These run BEFORE training, locally and in GitHub Actions. If any fails, the pipeline stops.

  Local (full data):     pytest tests/test_data.py -v
  CI (small sample):     DATA_DIR=tests/sample_data pytest tests/test_data.py -v
"""

import os

import numpy as np
import pandas as pd

DATA_DIR = os.environ.get("DATA_DIR", "data/processed")

train = pd.read_parquet(os.path.join(DATA_DIR, "train.parquet"))
val = pd.read_parquet(os.path.join(DATA_DIR, "validation.parquet"))
test = pd.read_parquet(os.path.join(DATA_DIR, "test.parquet"))
splits = {"train": train, "validation": val, "test": test}

KEYS = ["tr_build_id", "gh_project_name", "gh_build_started_at"]
TARGET = "is_broken"

# The 14 columns CW1 left as 0/1 (not scaled)
BINARY_COLS = [
    "gh_is_pr", "gh_by_core_team_member", "desc_missing_flag", "build_is_weekend",
    "gh_lang_java", "gh_lang_python", "gh_lang_ruby",
    "branch_group_master", "branch_group_other", "branch_group_trunk",
    "prev_build_status_passed", "prev_build_status_unknown",
    "git_prev_commit_resolution_status_merge_found",
    "git_prev_commit_resolution_status_no_previous_build",
]

# The 25 columns CW1 standardised with the scaler
SCALED_COLS = [
    "gh_team_size", "gh_test_cases_per_kloc", "gh_repo_age", "gh_repo_num_commits", "tr_build_number",
    "build_hour", "build_weekday", "git_num_all_built_commits_log", "gh_num_issue_comments_log",
    "gh_num_commit_comments_log", "gh_num_pr_comments_log", "git_diff_src_churn_log",
    "gh_diff_files_added_log", "gh_diff_files_deleted_log", "gh_diff_files_modified_log",
    "gh_diff_tests_added_log", "gh_diff_tests_deleted_log", "gh_diff_src_files_log",
    "gh_diff_other_files_log", "gh_num_commits_on_files_touched_log", "gh_sloc_log",
    "gh_test_lines_per_kloc_log", "gh_asserts_cases_per_kloc_log",
    "gh_description_complexity_log", "pr_age_hours_log",
]


# ---------- 1. Schema ----------
def test_expected_columns_present():
    expected = set(KEYS + [TARGET] + BINARY_COLS + SCALED_COLS)
    for name, df in splits.items():
        missing = expected - set(df.columns)
        assert not missing, "%s is missing columns: %s" % (name, sorted(missing))


def test_same_columns_in_all_splits():
    assert list(train.columns) == list(val.columns) == list(test.columns)


def test_feature_count_is_39():
    features = [c for c in train.columns if c not in KEYS and c != TARGET]
    assert len(features) == 39


# ---------- 2. Completeness and value ranges ----------
def test_no_missing_values():
    for name, df in splits.items():
        assert df.isnull().sum().sum() == 0, "%s has missing values" % name


def test_target_is_binary():
    for name, df in splits.items():
        assert set(df[TARGET].unique()) <= {0, 1}, "%s target is not 0/1" % name


def test_binary_columns_are_0_or_1():
    for name, df in splits.items():
        for col in BINARY_COLS:
            assert set(df[col].unique()) <= {0, 1}, "%s.%s has values other than 0/1" % (name, col)


def test_scaled_columns_are_finite_numbers():
    for name, df in splits.items():
        values = df[SCALED_COLS].to_numpy(dtype=float)
        assert np.isfinite(values).all(), "%s has infinite values" % name


def test_broken_rate_in_expected_range():
    # CW1 rates were 25.6% / 19.9% / 21.1%; a rate outside 10-40% means something broke upstream
    for name, df in splits.items():
        rate = df[TARGET].mean()
        assert 0.10 <= rate <= 0.40, "%s broken rate %.3f is outside 10-40%%" % (name, rate)


# ---------- 3. Leakage protection ----------
def test_no_post_build_columns():
    # Anything only known after the build ran must not be a feature
    for name, df in splits.items():
        for col in df.columns:
            assert not col.startswith("tr_log_"), "%s has leakage column %s" % (name, col)
            assert col not in ["tr_status", "tr_duration", "tr_jobs", "tr_job_id"], "%s has leakage column %s" % (name, col)


def test_one_row_per_build():
    all_ids = pd.concat([train["tr_build_id"], val["tr_build_id"], test["tr_build_id"]])
    assert all_ids.is_unique, "a build appears more than once (within or across splits)"


def test_splits_are_in_time_order():
    # Chronological split: no validation/test build may be older than a training build
    assert train["gh_build_started_at"].max() <= val["gh_build_started_at"].min()
    assert val["gh_build_started_at"].max() <= test["gh_build_started_at"].min()


def test_train_is_largest_split():
    assert len(train) > len(val) and len(train) > len(test)
