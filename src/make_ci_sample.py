"""
make_ci_sample.py  -  COM774 CW2: small data sample for GitHub Actions

The full CW1 data (about 50 MB, versioned in Azure ML) is not stored in GitHub.
GitHub Actions runs the tests and a smoke training run on this small random sample instead.
Run once, then commit the tests/sample_data folder.

  python src/make_ci_sample.py
"""

import os

import pandas as pd

SOURCE_DIR = "data/processed"
TARGET_DIR = "tests/sample_data"
SIZES = {"train": 6000, "validation": 1500, "test": 1500}

os.makedirs(TARGET_DIR, exist_ok=True)

for name, n_rows in SIZES.items():
    df = pd.read_parquet(os.path.join(SOURCE_DIR, name + ".parquet"))
    sample = df.sample(n=n_rows, random_state=42).sort_values("gh_build_started_at")
    sample.to_parquet(os.path.join(TARGET_DIR, name + ".parquet"), index=False)
    print("%-10s %5d rows   broken rate %.3f" % (name, len(sample), sample["is_broken"].mean()))

print("Saved to", TARGET_DIR)
