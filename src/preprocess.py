"""Basket one-hot encoding, categorization validation, and feature preparation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import pandas as pd
import yaml

from load_data import load_transactions


def load_allowed_categories(config_path: Path) -> List[str]:
    """Loads valid waste categories defined in BMW rules configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)
    return list(cfg["category_bin_mapping"].keys())


def encode_baskets(
    df: pd.DataFrame,
    item_col: str = "items",
    sep: str = "|",
    allowed_categories: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Converts transaction rows with delimited items into a boolean one-hot encoded matrix.

    Parameters
    ----------
    df : pd.DataFrame
        Transaction DataFrame with `txn_id`, `department`, and `items`.
    item_col : str
        Column name containing item strings.
    sep : str
        Delimiter separating categories in the string.
    allowed_categories : Optional[Sequence[str]]
        Expected universe of categories. If specified, columns are strictly ordered
        and missing categories are zero-filled.

    Returns
    -------
    pd.DataFrame
        One-hot encoded boolean matrix with metadata columns `txn_id`, `department`, `shift`
        retained as index or prefixed columns.
    """
    if item_col not in df.columns:
        raise ValueError(f"Column '{item_col}' not found in DataFrame.")

    # Split item strings into lists
    item_series = df[item_col].astype(str).str.split(sep)

    # Validate categories against allowed list if provided
    if allowed_categories is not None:
        allowed_set = set(allowed_categories)
        all_found = {item for sublist in item_series for item in sublist if item}
        unknown = all_found - allowed_set
        if unknown:
            raise ValueError(
                f"Unknown waste category detected: {sorted(unknown)}. "
                f"Must be one of {sorted(allowed_set)}"
            )

    # Explode and cross-tabulate to get one-hot encoding efficiently
    exploded = df[["txn_id", "department", "shift"]].copy()
    exploded["item"] = item_series
    exploded = exploded.explode("item")
    exploded = exploded[exploded["item"].str.len() > 0]

    # Create dummy matrix
    dummies = pd.crosstab(exploded["txn_id"], exploded["item"]) > 0

    # Ensure all allowed categories exist as columns (even if 0 occurrence)
    if allowed_categories is not None:
        for cat in allowed_categories:
            if cat not in dummies.columns:
                dummies[cat] = False
        dummies = dummies[list(allowed_categories)]

    # Join metadata back (department, shift)
    meta = df[["txn_id", "department", "shift"]].drop_duplicates("txn_id").set_index("txn_id")
    encoded_df = meta.join(dummies, how="right")

    return encoded_df


def save_encoded_baskets(encoded_df: pd.DataFrame, output_path: Path) -> None:
    """Saves encoded basket DataFrame to Parquet for fast I/O."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Convert index (txn_id) to column for serialization
    out = encoded_df.reset_index()
    out.to_parquet(output_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess and encode waste transaction baskets.")
    parser.add_argument("--input", type=str, default="data/raw/transactions_simulated.csv", help="Input CSV path")
    parser.add_argument("--output", type=str, default="data/processed/baskets.parquet", help="Output Parquet path")
    parser.add_argument("--config", type=str, default="config/bmw_rules.yaml", help="BMW rules config path")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / args.input
    output_path = project_root / args.output
    config_path = project_root / args.config

    allowed_cats = load_allowed_categories(config_path)
    print(f"Loaded {len(allowed_cats)} allowed categories from {config_path}")

    df, is_sim = load_transactions(input_path)
    print(f"Loaded {len(df)} transactions (simulated={is_sim})")

    encoded = encode_baskets(df, allowed_categories=allowed_cats)
    save_encoded_baskets(encoded, output_path)
    print(f"Successfully encoded {len(encoded)} baskets. Shape: {encoded.shape}")
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
