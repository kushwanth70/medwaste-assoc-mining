"""Unit tests for transaction basket encoding and validation."""

import pandas as pd
import pytest

from preprocess import encode_baskets


def test_encode_baskets_success():
    data = {
        "txn_id": ["TXN_001", "TXN_002", "TXN_003"],
        "department": ["ICU", "ICU", "OT"],
        "shift": ["morning", "afternoon", "morning"],
        "items": ["gloves|needle_sharps", "gloves|IV_tubing", "gloves|blood_soiled_dressing|needle_sharps"],
    }
    df = pd.DataFrame(data)
    allowed = ["gloves", "needle_sharps", "IV_tubing", "blood_soiled_dressing", "glass_vial"]

    encoded = encode_baskets(df, allowed_categories=allowed)

    assert len(encoded) == 3
    # Check that boolean columns match allowed categories
    for cat in allowed:
        assert cat in encoded.columns

    # Verify specific row values
    # TXN_001 has gloves and needle_sharps
    row1 = encoded.loc["TXN_001"]
    assert row1["gloves"] == True
    assert row1["needle_sharps"] == True
    assert row1["IV_tubing"] == False
    assert row1["glass_vial"] == False


def test_encode_baskets_unknown_category_raises():
    data = {
        "txn_id": ["TXN_001"],
        "department": ["ICU"],
        "shift": ["morning"],
        "items": ["gloves|radioactive_uranium"],
    }
    df = pd.DataFrame(data)
    allowed = ["gloves", "needle_sharps"]

    with pytest.raises(ValueError, match="Unknown waste category detected"):
        encode_baskets(df, allowed_categories=allowed)


def test_encode_baskets_missing_items_col():
    df = pd.DataFrame({"txn_id": ["TXN_001"], "department": ["ICU"]})
    with pytest.raises(ValueError, match="Column 'items' not found"):
        encode_baskets(df)
