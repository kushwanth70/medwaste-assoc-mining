"""Transaction data loader with schema validation for simulated and real CSVs.

Supports both synthetic benchmark data and real hospital collection logs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple, Union

import pandas as pd

REQUIRED_COLUMNS = ["txn_id", "timestamp", "department", "shift", "items", "bag_count"]


def check_is_simulated(path: Path) -> bool:
    """Inspects header lines to detect if dataset contains a simulation notice."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            for _ in range(5):
                line = f.readline()
                if not line:
                    break
                if "SIMULATED" in line.upper():
                    return True
    except Exception:
        pass
    return False


def load_transactions(filepath: Union[str, Path]) -> Tuple[pd.DataFrame, bool]:
    """Loads a transaction CSV, validates schema, and returns (df, is_simulated).

    Parameters
    ----------
    filepath : str or Path
        Path to the CSV file.

    Returns
    -------
    Tuple[pd.DataFrame, bool]
        Validated DataFrame and a boolean flag indicating if the source is simulated.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If required schema columns are missing or data is malformed.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Transaction file not found: {path}")

    is_simulated = check_is_simulated(path)

    # Read CSV, skipping comment lines starting with '#'
    df = pd.read_csv(path, comment="#")

    # Check for missing columns
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Schema validation error: Missing required column(s): {missing_cols}. "
            f"Required schema: {REQUIRED_COLUMNS}"
        )

    # Coerce and clean basic types
    df["txn_id"] = df["txn_id"].astype(str)
    df["department"] = df["department"].astype(str).str.strip()
    df["shift"] = df["shift"].astype(str).str.strip().str.lower()
    df["items"] = df["items"].astype(str).str.strip()
    df["bag_count"] = pd.to_numeric(df["bag_count"], errors="coerce").fillna(1).astype(int)

    # Parse timestamps
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    # Drop any records with empty or null items
    initial_count = len(df)
    df = df[df["items"].str.len() > 0].copy()
    if len(df) < initial_count:
        print(f"Warning: Dropped {initial_count - len(df)} rows with empty items.")

    return df, is_simulated


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and inspect a transaction CSV.")
    parser.add_argument("--input", type=str, default="data/raw/transactions_simulated.csv", help="CSV path")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / args.input

    try:
        df, is_sim = load_transactions(input_path)
        print(f"Successfully loaded {len(df)} transactions from {input_path}")
        print(f"Dataset type: {'SIMULATED' if is_sim else 'REAL / USER-PROVIDED'}")
        print(f"Departments present: {sorted(df['department'].unique().tolist())}")
        print(f"Shifts: {sorted(df['shift'].unique().tolist())}")
        print(df.head(3))
    except Exception as e:
        print(f"Error loading {input_path}: {e}")


if __name__ == "__main__":
    main()
