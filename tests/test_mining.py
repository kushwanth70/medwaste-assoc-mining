"""Unit tests for FP-Growth vs Apriori parity and planted pattern recovery."""

import pandas as pd
import pytest

from mining import generate_rules_from_itemsets, mine_frequent_itemsets


def test_fpgrowth_and_apriori_parity_on_toy_dataset():
    """Validates that FP-Growth and Apriori yield identical frequent itemsets on identical data."""
    # Simple binary basket matrix
    toy_data = pd.DataFrame({
        "gloves": [True, True, True, False, True, True, False, True],
        "needle_sharps": [True, False, True, True, True, True, False, False],
        "IV_tubing": [False, True, True, True, False, True, False, True],
        "glass_vial": [False, False, True, False, False, False, True, False],
    })

    itemsets_fp, _ = mine_frequent_itemsets(toy_data, algorithm="fpgrowth", min_support=0.25)
    itemsets_ap, _ = mine_frequent_itemsets(toy_data, algorithm="apriori", min_support=0.25)

    # Sort itemsets by canonical string for direct comparison
    fp_sets = sorted([sorted(list(x)) for x in itemsets_fp["itemsets"]])
    ap_sets = sorted([sorted(list(x)) for x in itemsets_ap["itemsets"]])

    assert fp_sets == ap_sets
    assert len(itemsets_fp) == len(itemsets_ap)

    # Verify rules generated from both match
    rules_fp = generate_rules_from_itemsets(itemsets_fp, min_confidence=0.5)
    rules_ap = generate_rules_from_itemsets(itemsets_ap, min_confidence=0.5)

    assert len(rules_fp) == len(rules_ap)


def test_planted_hidden_patterns_recovery():
    """Validates that planted co-occurrence bundles (e.g. H1: cytotoxic, gloves, syringe)

    are successfully discovered with high lift (>= 2.0) when present in the dataset.
    """
    # Create synthetic dataset with strongly planted bundle
    records = []
    # 200 normal transactions
    for _ in range(200):
        records.append({"gloves": True, "needle_sharps": True, "cytotoxic_waste": False, "syringe_no_needle": False})
    # 50 Oncology transactions with planted H1 pattern {cytotoxic_waste, gloves, syringe_no_needle}
    for _ in range(50):
        records.append({"gloves": True, "needle_sharps": False, "cytotoxic_waste": True, "syringe_no_needle": True})

    df = pd.DataFrame(records)

    frequent_itemsets, _ = mine_frequent_itemsets(df, algorithm="fpgrowth", min_support=0.10)
    rules = generate_rules_from_itemsets(frequent_itemsets, min_confidence=0.5, min_lift=1.5)

    assert not rules.empty
    # Look for cytotoxic_waste -> syringe_no_needle or vice versa
    h1_rules = rules[
        rules["antecedents"].apply(lambda s: "cytotoxic_waste" in s)
        & rules["consequents"].apply(lambda s: "syringe_no_needle" in s)
    ]
    assert len(h1_rules) > 0
    # Lift must be >= 2.0 because cytotoxic_waste and syringe_no_needle strictly co-occur
    assert h1_rules.iloc[0]["lift"] >= 2.0
