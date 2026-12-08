"""Unit tests for association rule metrics, scoring, and composite ranking."""

import numpy as np
import pandas as pd
import pytest

from metrics import (
    compute_all_metrics,
    compute_metrics_from_scratch,
    department_specificity_score,
    format_itemset,
    rank_rules,
    rule_to_string,
)


def test_format_itemset_and_rule_to_string():
    items = {"gloves", "needle_sharps"}
    formatted = format_itemset(items)
    assert formatted == "gloves, needle_sharps"

    rule_str = rule_to_string({"gloves"}, {"needle_sharps"})
    assert rule_str == "gloves -> needle_sharps"


def test_hand_checkable_toy_metrics():
    """Hand-calculated ground truth test.

    Total transactions N = 10
    Transactions containing:
      A: 6 (support = 0.60)
      B: 5 (support = 0.50)
      A and B: 4 (support = 0.40)

    Expected values:
      Confidence(A -> B) = 4 / 6 = 0.666667
      Lift(A -> B)       = 0.666667 / 0.50 = 1.333333
      Leverage(A -> B)   = 0.40 - (0.60 * 0.50) = 0.40 - 0.30 = 0.100000
      Conviction(A -> B) = (1 - 0.50) / (1 - 0.666667) = 0.50 / 0.333333 = 1.500000
    """
    res = compute_metrics_from_scratch(support_ab=0.40, support_a=0.60, support_b=0.50)

    assert pytest.approx(res["support"], abs=1e-4) == 0.40
    assert pytest.approx(res["confidence"], abs=1e-4) == 0.6667
    assert pytest.approx(res["lift"], abs=1e-4) == 1.3333
    assert pytest.approx(res["leverage"], abs=1e-4) == 0.1000
    assert pytest.approx(res["conviction"], abs=1e-4) == 1.5000


def test_department_specificity_score():
    # Elevated lift in department vs global
    dss_high = department_specificity_score(dept_lift=3.0, global_lift=1.5)
    assert pytest.approx(dss_high, abs=1e-4) == 2.0

    # Lower lift in department
    dss_low = department_specificity_score(dept_lift=1.0, global_lift=2.0)
    assert pytest.approx(dss_low, abs=1e-4) == 0.5

    # Zero or missing cases
    assert department_specificity_score(dept_lift=0.0, global_lift=1.0) == 0.0
    assert department_specificity_score(dept_lift=2.5, global_lift=0.0) == 2.5


def test_composite_ranking():
    rules_data = [
        {
            "antecedents": frozenset(["needle_sharps"]),
            "consequents": frozenset(["gloves"]),
            "antecedent support": 0.5,
            "consequent support": 0.6,
            "support": 0.4,
            "confidence": 0.8,
            "lift": 1.33,
            "department_specificity_score": 1.2,
        },
        {
            "antecedents": frozenset(["cytotoxic_waste"]),
            "consequents": frozenset(["gloves"]),
            "antecedent support": 0.2,
            "consequent support": 0.6,
            "support": 0.18,
            "confidence": 0.9,
            "lift": 3.5,
            "department_specificity_score": 2.8,
        },
    ]
    df = pd.DataFrame(rules_data)
    ranked = rank_rules(df)

    assert "composite_score" in ranked.columns
    assert "rank" in ranked.columns
    assert len(ranked) == 2
    # The rule with higher lift (3.5) and higher DSS (2.8) must be ranked #1
    assert ranked.iloc[0]["lift"] == 3.5
    assert ranked.iloc[0]["rank"] == 1
