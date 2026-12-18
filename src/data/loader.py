"""Loading and validation of the processed BookFinder dataset."""
from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = ["book_id", "description", "genre"]


def load_books(path):
    """
    Load the processed books dataset.

    Returns:
        pandas.DataFrame containing the validated book records.

    Raises:
        ValueError: missing required columns, duplicate book_id values,
            or empty book_id / description values.
    """
    # keep_default_na=False so an empty title stays "" instead of NaN.
    df = pd.read_csv(path, dtype=str, encoding="utf-8", keep_default_na=False)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing required columns: {missing}")

    for col in REQUIRED_COLUMNS:
        df[col] = df[col].str.strip()

    dup = df["book_id"].duplicated(keep=False)
    if dup.any():
        examples = df.loc[dup, "book_id"].unique()[:5].tolist()
        raise ValueError(
            f"{path}: {int(df['book_id'].duplicated().sum())} duplicate book_id "
            f"values (e.g. {examples})"
        )
    if (df["book_id"] == "").any():
        raise ValueError(f"{path}: empty book_id values found")
    if (df["description"] == "").any():
        raise ValueError(f"{path}: empty descriptions found")

    return df
