"""Unit tests for transaction data loading and schema validation."""

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from load_data import check_is_simulated, load_transactions


def test_load_valid_simulated_transactions():
    content = """# SIMULATED DATA - Bio-Medical Waste Association Mining
txn_id,timestamp,department,shift,items,bag_count
TXN_000001,2026-01-01 08:30:00,ICU,morning,gloves|needle_sharps,2
TXN_000002,2026-01-01 09:15:00,OT,morning,blood_soiled_dressing|gloves,3
"""
    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".csv") as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        assert check_is_simulated(tmp_path) is True
        df, is_sim = load_transactions(tmp_path)
        assert is_sim is True
        assert len(df) == 2
        assert "department" in df.columns
        assert df.iloc[0]["department"] == "ICU"
        assert df.iloc[0]["bag_count"] == 2
    finally:
        tmp_path.unlink()


def test_load_missing_required_column_raises():
    content = """txn_id,department,shift,items
TXN_000001,ICU,morning,gloves
"""
    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".csv") as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        with pytest.raises(ValueError, match="Missing required column"):
            load_transactions(tmp_path)
    finally:
        tmp_path.unlink()


def test_load_nonexistent_file_raises():
    with pytest.raises(FileNotFoundError):
        load_transactions(Path("non_existent_file_xyz.csv"))
