"""Metric calculations, department-specificity scoring, and composite rule ranking."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Union

import numpy as np
import pandas as pd


def format_itemset(itemset: Union[Set[str], frozenset, List[str]]) -> str:
    """Formats an itemset into a consistent, sorted, comma-separated string."""
    return ", ".join(sorted(list(itemset)))


def rule_to_string(antecedents: Union[Set[str], frozenset], consequents: Union[Set[str], frozenset]) -> str:
    """Converts antecedents and consequents into standard rule string: 'A, B -> C'."""
    ant_str = format_itemset(antecedents)
    con_str = format_itemset(consequents)
    return f"{ant_str} -> {con_str}"


def compute_metrics_from_scratch(
    support_ab: float,
    support_a: float,
    support_b: float,
) -> Dict[str, float]:
    """Computes association metrics from exact support counts for validation."""
    if support_a <= 0:
        return {"support": 0.0, "confidence": 0.0, "lift": 0.0, "leverage": 0.0, "conviction": 1.0}

    confidence = support_ab / support_a
    lift = confidence / support_b if support_b > 0 else 0.0
    leverage = support_ab - (support_a * support_b)

    if confidence >= 1.0:
        conviction = float("inf")
    else:
        conviction = (1.0 - support_b) / (1.0 - confidence) if (1.0 - confidence) > 0 else float("inf")

    return {
        "support": round(support_ab, 6),
        "confidence": round(confidence, 6),
        "lift": round(lift, 6),
        "leverage": round(leverage, 6),
        "conviction": round(conviction, 6) if conviction != float("inf") else 999.0,
    }


def department_specificity_score(dept_lift: float, global_lift: float) -> float:
    """Computes Department-Specificity Score (DSS) = dept_lift / global_lift.

    High DSS indicates the association is distinctively strong in this department
    relative to the hospital-wide baseline.
    """
    if pd.isna(dept_lift) or dept_lift <= 0:
        return 0.0
    if pd.isna(global_lift) or global_lift <= 0:
        # If not observed globally or zero, fallback to dept_lift
        return float(dept_lift)
    return float(dept_lift / global_lift)


def compute_all_metrics(rules_df: pd.DataFrame) -> pd.DataFrame:
    """Enriches mlxtend association rules with clean formatted strings and verified metrics."""
    if rules_df.empty:
        return rules_df.copy()

    df = rules_df.copy()

    # Create string columns for readability and reporting
    df["antecedents_str"] = df["antecedents"].apply(format_itemset)
    df["consequents_str"] = df["consequents"].apply(format_itemset)
    df["rule"] = df.apply(lambda r: f"{r['antecedents_str']} -> {r['consequents_str']}", axis=1)

    # Ensure leverage and conviction exist
    if "leverage" not in df.columns:
        df["leverage"] = df["support"] - (df["antecedent support"] * df["consequent support"])

    if "conviction" not in df.columns:
        df["conviction"] = df.apply(
            lambda r: (1.0 - r["consequent support"]) / (1.0 - r["confidence"])
            if r["confidence"] < 1.0 else 999.0,
            axis=1,
        )

    # Replace inf conviction values for stable serialization
    df["conviction"] = df["conviction"].replace([np.inf, -np.inf], 999.0)

    return df


def add_department_specificity(
    dept_rules_df: pd.DataFrame,
    global_rules_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merges global rule lift into department rules to compute DSS."""
    if dept_rules_df.empty:
        return dept_rules_df.copy()

    df = dept_rules_df.copy()
    if global_rules_df.empty:
        df["global_lift"] = 1.0
        df["department_specificity_score"] = df["lift"]
        return df

    # Map rule string to global lift
    global_lift_map = dict(zip(global_rules_df["rule"], global_rules_df["lift"]))
    df["global_lift"] = df["rule"].map(global_lift_map).fillna(1.0)
    df["department_specificity_score"] = df.apply(
        lambda r: department_specificity_score(r["lift"], r["global_lift"]),
        axis=1,
    )
    return df


def rank_rules(
    rules_df: pd.DataFrame,
    weights: Optional[Dict[str, float]] = None,
    top_n: Optional[int] = None,
) -> pd.DataFrame:
    """Computes composite score and ranks association rules.

    Composite score formula:
        Score = w_lift * norm(lift) + w_conf * norm(confidence)
              + w_dss * norm(DSS) + w_sup * norm(support)
    """
    if rules_df.empty:
        return rules_df.copy()

    df = rules_df.copy()

    default_weights = {
        "lift": 0.40,
        "confidence": 0.30,
        "department_specificity_score": 0.20,
        "support": 0.10,
    }
    w = weights or default_weights

    # Ensure DSS exists
    if "department_specificity_score" not in df.columns:
        df["department_specificity_score"] = 1.0

    # Min-max normalization helper
    def min_max_norm(series: pd.Series) -> pd.Series:
        s_min = series.min()
        s_max = series.max()
        if s_max - s_min > 1e-9:
            return (series - s_min) / (s_max - s_min)
        return pd.Series(1.0, index=series.index)

    norm_lift = min_max_norm(df["lift"])
    norm_conf = min_max_norm(df["confidence"])
    norm_dss = min_max_norm(df["department_specificity_score"])
    norm_sup = min_max_norm(df["support"])

    df["composite_score"] = (
        w.get("lift", 0.40) * norm_lift
        + w.get("confidence", 0.30) * norm_conf
        + w.get("department_specificity_score", 0.20) * norm_dss
        + w.get("support", 0.10) * norm_sup
    )

    df = df.sort_values(by=["composite_score", "lift", "confidence"], ascending=[False, False, False])
    df["rank"] = range(1, len(df) + 1)

    if top_n is not None:
        df = df.head(top_n)

    return df
