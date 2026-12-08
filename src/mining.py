"""Frequent itemset mining and association rule generation via FP-Growth and Apriori.

Includes runtime benchmarking, global and department-specific mining pipelines.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import yaml
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

from metrics import add_department_specificity, compute_all_metrics, rank_rules


def extract_item_columns(encoded_df: pd.DataFrame) -> List[str]:
    """Returns the names of boolean category columns, excluding metadata."""
    meta_cols = {"txn_id", "department", "shift"}
    return [col for col in encoded_df.columns if col not in meta_cols]


def mine_frequent_itemsets(
    encoded_df: pd.DataFrame,
    algorithm: str = "fpgrowth",
    min_support: float = 0.005,
    max_len: Optional[int] = 4,
) -> Tuple[pd.DataFrame, float]:
    """Runs FP-Growth or Apriori on one-hot boolean items.

    Returns
    -------
    Tuple[pd.DataFrame, float]
        (frequent_itemsets_df, runtime_seconds)
    """
    item_cols = extract_item_columns(encoded_df)
    items_bool = encoded_df[item_cols].astype(bool)

    t0 = time.perf_counter()
    if algorithm.lower() == "fpgrowth":
        itemsets = fpgrowth(items_bool, min_support=min_support, use_colnames=True, max_len=max_len)
    elif algorithm.lower() == "apriori":
        itemsets = apriori(items_bool, min_support=min_support, use_colnames=True, max_len=max_len)
    else:
        raise ValueError(f"Unknown mining algorithm: {algorithm}. Must be 'fpgrowth' or 'apriori'.")
    t1 = time.perf_counter()

    elapsed = round(t1 - t0, 4)
    return itemsets, elapsed


def generate_rules_from_itemsets(
    frequent_itemsets: pd.DataFrame,
    min_confidence: float = 0.40,
    min_lift: float = 1.0,
) -> pd.DataFrame:
    """Generates association rules from frequent itemsets and filters by metric thresholds."""
    if frequent_itemsets.empty:
        return pd.DataFrame()

    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=min_confidence,
    )

    if rules.empty:
        return pd.DataFrame()

    # Filter by minimum lift
    if min_lift > 0:
        rules = rules[rules["lift"] >= min_lift].copy()

    # Compute additional metrics and format text columns
    rules = compute_all_metrics(rules)
    return rules


def run_mining_benchmark(
    encoded_df: pd.DataFrame,
    min_support: float = 0.005,
    sample_size: int = 10000,
) -> Dict[str, Any]:
    """Runs runtime and itemset count comparison between FP-Growth and Apriori."""
    item_cols = extract_item_columns(encoded_df)
    # Take sample for fair and fast comparison
    sample_df = encoded_df.sample(n=min(sample_size, len(encoded_df)), random_state=42)

    _, fpg_time = mine_frequent_itemsets(sample_df, algorithm="fpgrowth", min_support=min_support)
    _, apr_time = mine_frequent_itemsets(sample_df, algorithm="apriori", min_support=min_support)

    # Full FP-Growth run time
    full_fpg_itemsets, full_fpg_time = mine_frequent_itemsets(encoded_df, algorithm="fpgrowth", min_support=min_support)

    speedup = round(apr_time / max(fpg_time, 1e-4), 2)
    benchmark = {
        "sample_size": len(sample_df),
        "total_records": len(encoded_df),
        "min_support": min_support,
        "sample_apriori_time_sec": apr_time,
        "sample_fpgrowth_time_sec": fpg_time,
        "sample_speedup_factor": speedup,
        "full_fpgrowth_time_sec": full_fpg_time,
        "total_frequent_itemsets": len(full_fpg_itemsets),
    }
    return benchmark


def mine_pipeline(
    encoded_df: pd.DataFrame,
    config: Dict[str, Any],
    output_dir: Path,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], Dict[str, Any]]:
    """Runs global and per-department association rule mining, calculates DSS and composite ranks."""
    output_dir.mkdir(parents=True, exist_ok=True)

    mining_cfg = config.get("mining", {})
    min_sup = mining_cfg.get("default_min_support", 0.005)
    min_conf = mining_cfg.get("default_min_confidence", 0.40)
    min_lift = mining_cfg.get("default_min_lift", 1.0)
    max_len = mining_cfg.get("max_itemset_length", 4)
    weights = config.get("composite_rank_weights", None)

    # 1. Benchmark comparison
    benchmark = run_mining_benchmark(encoded_df, min_support=min_sup)
    with open(output_dir / "mining_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(benchmark, f, indent=2)

    # 2. Mine globally
    print("Mining hospital-wide frequent itemsets with FP-Growth...")
    global_itemsets, _ = mine_frequent_itemsets(encoded_df, algorithm="fpgrowth", min_support=min_sup, max_len=max_len)
    global_rules = generate_rules_from_itemsets(global_itemsets, min_confidence=min_conf, min_lift=min_lift)
    if not global_rules.empty:
        global_rules["department"] = "GLOBAL"
        global_rules["department_specificity_score"] = 1.0
        global_rules = rank_rules(global_rules, weights=weights)
        global_rules.to_csv(output_dir / "rules_global.csv", index=False)
        print(f"Generated {len(global_rules)} global association rules.")
    else:
        print("Warning: No global rules found at given thresholds.")

    # 3. Mine per department
    dept_rules_dict: Dict[str, pd.DataFrame] = {}
    departments = sorted(encoded_df["department"].unique().tolist())

    for dept in departments:
        dept_subset = encoded_df[encoded_df["department"] == dept]
        dept_itemsets, _ = mine_frequent_itemsets(dept_subset, algorithm="fpgrowth", min_support=min_sup, max_len=max_len)
        dept_rules = generate_rules_from_itemsets(dept_itemsets, min_confidence=min_conf, min_lift=min_lift)

        if not dept_rules.empty:
            dept_rules["department"] = dept
            dept_rules = add_department_specificity(dept_rules, global_rules)
            dept_rules = rank_rules(dept_rules, weights=weights)
            dept_rules_dict[dept] = dept_rules

            # Save per-dept CSV
            dept_filename = f"rules_{dept.lower().replace(' ', '_')}.csv"
            dept_rules.to_csv(output_dir / dept_filename, index=False)
            print(f"  [{dept}] {len(dept_rules)} rules mined.")
        else:
            dept_rules_dict[dept] = pd.DataFrame()
            print(f"  [{dept}] 0 rules mined.")

    return global_rules, dept_rules_dict, benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine association rules globally and per department.")
    parser.add_argument("--baskets", type=str, default="data/processed/baskets.parquet", help="Baskets Parquet path")
    parser.add_argument("--config", type=str, default="config/bmw_rules.yaml", help="Config YAML path")
    parser.add_argument("--output-dir", type=str, default="data/processed", help="Output directory")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    baskets_path = project_root / args.baskets
    config_path = project_root / args.config
    output_dir = project_root / args.output_dir

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print(f"Loading encoded baskets from {baskets_path}...")
    encoded_df = pd.read_parquet(baskets_path)
    print(f"Baskets loaded: {encoded_df.shape}")

    mine_pipeline(encoded_df, cfg, output_dir)
    print("Mining stage completed successfully.")


if __name__ == "__main__":
    main()
