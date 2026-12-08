"""Unit tests for contamination risk event simulation and determinism."""

import numpy as np
import pandas as pd
import pytest

from simulation import evaluate_transaction_risk, run_simulation


def test_evaluate_transaction_risk_behavior():
    category_to_bin = {
        "needle_sharps": "White",
        "gloves": "Red",
        "food_waste": "General",
    }
    # Case 1: Station has only Red and General; item needs White
    # Missing bin -> must trigger risk event regardless of compliance
    rng = np.random.default_rng(42)
    risk_structural = evaluate_transaction_risk(
        items_list=["gloves", "needle_sharps"],
        available_bins=["Red", "General"],
        category_to_bin=category_to_bin,
        compliance_rate=1.0,  # Even with 100% compliance
        rng=rng,
    )
    assert risk_structural is True

    # Case 2: All required bins present (Red, White), 100% compliance
    risk_perfect = evaluate_transaction_risk(
        items_list=["gloves", "needle_sharps"],
        available_bins=["Red", "White", "General"],
        category_to_bin=category_to_bin,
        compliance_rate=1.0,
        rng=rng,
    )
    assert risk_perfect is False


def test_simulation_determinism_and_ranges():
    # Setup miniature synthetic dataset
    tx_data = pd.DataFrame({
        "department": ["ICU", "Dental", "GeneralWard", "ICU"] * 50,
        "items": ["gloves|needle_sharps", "needle_sharps|dental_sharps", "food_waste|paper_waste", "gloves|IV_tubing"] * 50,
    })

    redesign_recoms = {
        "ICU": {"recommended_bins": ["Yellow", "Red", "White", "General"]},
        "Dental": {"recommended_bins": ["White", "Red", "General"]},
        "GeneralWard": {"recommended_bins": ["General", "Red"]},
    }

    bmw_cfg = {
        "category_bin_mapping": {
            "gloves": "Red",
            "needle_sharps": "White",
            "dental_sharps": "White",
            "food_waste": "General",
            "paper_waste": "General",
            "IV_tubing": "Red",
        },
        "baseline_bin_layout": {
            "bins_present": ["Yellow", "Red", "White", "Blue", "General"]
        },
    }

    # Run with seed=42 twice
    res1 = run_simulation(tx_data, redesign_recoms, bmw_cfg, n_runs=10, compliance_rate=0.75, random_seed=42)
    res2 = run_simulation(tx_data, redesign_recoms, bmw_cfg, n_runs=10, compliance_rate=0.75, random_seed=42)

    # Assert exact deterministic match
    assert res1["baseline_contamination_rate"]["mean"] == res2["baseline_contamination_rate"]["mean"]
    assert res1["redesign_contamination_rate"]["mean"] == res2["redesign_contamination_rate"]["mean"]
    assert res1["projected_contamination_reduction_percent"]["mean"] == res2["projected_contamination_reduction_percent"]["mean"]

    # Check that CI range is valid: low <= high
    ci_low, ci_high = res1["projected_contamination_reduction_percent"]["range_90_ci"]
    assert ci_low <= ci_high
