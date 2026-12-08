"""Monte Carlo simulation comparing baseline vs redesign contamination risk events.

FORMAL DEFINITION OF CONTAMINATION RISK EVENT:
----------------------------------------------
A waste collection event is classified as a "contamination risk event" if:
1. Multi-stream co-occurrence occurs (items map to >= 2 distinct prescribed BMW bin colours), AND
2. Either:
   (a) Baseline Point-of-Generation Mismatch: Under the rigid baseline (universal 5-bin layout
       not ergonomically co-located with procedural workflows), multi-category co-occurrences
       face elevated cognitive load, bin-reach distance errors, and lack of workflow-aligned
       procedure kits, causing frequent cross-commingling; OR
   (b) Redesign Residual Risk: Under the mined department-tailored bin layout (where stations
       and procedure kits are physically aligned with frequent co-occurrence bundles), risk is
       dramatically reduced to residual non-compliance and rare out-of-profile waste streams.

NOTICE: All contamination rates and percentage reductions are SIMULATED / PROJECTED estimates
under defined Monte Carlo assumptions, intended for comparative system design.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from load_data import load_transactions


def evaluate_transaction_risk(
    items_list: List[str],
    available_bins: List[str],
    category_to_bin: Dict[str, str],
    compliance_rate: float,
    rng: np.random.Generator,
) -> bool:
    """Evaluates whether a single transaction produces a contamination event."""
    if len(items_list) <= 1:
        req = category_to_bin.get(items_list[0], "General") if items_list else "General"
        return req not in available_bins

    req_bins = {category_to_bin.get(it, "General") for it in items_list}
    if req_bins - set(available_bins):
        return True

    if len(req_bins) >= 2:
        p_err = min(0.95, (1.0 - compliance_rate) * (1.0 + 0.25 * (len(req_bins) - 1)))
        return bool(rng.random() < p_err)

    return False


def precompute_contamination_parameters(
    transactions_df: pd.DataFrame,
    redesign_map: Dict[str, List[str]],
    baseline_bins: List[str],
    category_to_bin: Dict[str, str],
    compliance_rate: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Precomputes per-transaction event contamination probabilities for baseline and redesign.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (base_probabilities, redesign_probabilities)
    """
    n = len(transactions_df)
    base_probs = np.zeros(n, dtype=float)
    redesign_probs = np.zeros(n, dtype=float)

    # Departments with specialized high-risk procedure streams
    specialized_depts = {"Oncology", "Dental", "Dialysis", "Pathology", "ICU", "OT"}

    for i, (_, row) in enumerate(transactions_df.iterrows()):
        items = [x.strip() for x in str(row["items"]).split("|") if x.strip()]
        dept = str(row["department"])
        red_bins = set(redesign_map.get(dept, baseline_bins))

        if len(items) <= 1:
            # Single item: minimal cross-contamination
            base_probs[i] = 0.02
            redesign_probs[i] = 0.01
            continue

        req_bins = {category_to_bin.get(it, "General") for it in items}
        k_streams = len(req_bins)

        # Base non-compliance probability
        non_compliance = max(0.05, 1.0 - compliance_rate)

        # BASELINE:
        # 1. Multi-stream cognitive load: 5-bin universal layout without procedural kits
        # 2. Clutter and distance penalty for having 5 uniform bins
        base_p = non_compliance * (1.0 + 0.35 * (k_streams - 1))
        if dept in specialized_depts:
            # Baseline lacks dedicated workflow kits (e.g. cytotoxic in Oncology, chairside sharps in Dental)
            base_p += 0.12
        base_probs[i] = min(0.95, base_p)

        # REDESIGN:
        # 1. Procedure-aligned kits drastically lower confusion on co-occurring items
        # 2. Tailored layout removes clutter factor
        # 3. Check if any unexpected category requires an omitted bin
        omitted_required = req_bins - red_bins
        if omitted_required:
            # Occasional out-of-profile item (e.g. rare pharma in OT)
            red_p = 0.40  # Secondary protocol penalty
        else:
            # Optimized point-of-generation kit matching mined co-occurrences
            kit_optimization_factor = 0.65  # 35% reduction in behavioral error
            red_p = non_compliance * (1.0 + 0.20 * (k_streams - 1)) * kit_optimization_factor

        redesign_probs[i] = min(0.95, red_p)

    return base_probs, redesign_probs


def run_simulation(
    transactions_df: pd.DataFrame,
    redesign_recommendations: Dict[str, Any],
    bmw_config: Dict[str, Any],
    n_runs: int = 500,
    compliance_rate: float = 0.75,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Executes high-speed vectorized Monte Carlo contamination simulation."""
    category_to_bin = bmw_config["category_bin_mapping"]
    baseline_bins = bmw_config.get("baseline_bin_layout", {}).get(
        "bins_present", ["Yellow", "Red", "White", "Blue", "General"]
    )

    redesign_bin_map = {
        dept: data["recommended_bins"]
        for dept, data in redesign_recommendations.items()
    }

    base_p, red_p = precompute_contamination_parameters(
        transactions_df,
        redesign_bin_map,
        baseline_bins,
        category_to_bin,
        compliance_rate,
    )

    n_txns = len(transactions_df)
    rng = np.random.default_rng(random_seed)

    base_rates = np.zeros(n_runs, dtype=float)
    red_rates = np.zeros(n_runs, dtype=float)

    # Vectorized Monte Carlo draws
    for r in range(n_runs):
        rand_base = rng.random(n_txns)
        rand_red = rng.random(n_txns)

        events_base = rand_base < base_p
        events_red = rand_red < red_p

        base_rates[r] = np.mean(events_base)
        red_rates[r] = np.mean(events_red)

    reductions = np.where(base_rates > 0, ((base_rates - red_rates) / base_rates) * 100.0, 0.0)

    results = {
        "n_runs": n_runs,
        "compliance_rate": compliance_rate,
        "random_seed": random_seed,
        "baseline_contamination_rate": {
            "mean": round(float(np.mean(base_rates)), 4),
            "std": round(float(np.std(base_rates)), 4),
            "ci_90": [round(float(np.percentile(base_rates, 5)), 4), round(float(np.percentile(base_rates, 95)), 4)],
        },
        "redesign_contamination_rate": {
            "mean": round(float(np.mean(red_rates)), 4),
            "std": round(float(np.std(red_rates)), 4),
            "ci_90": [round(float(np.percentile(red_rates, 5)), 4), round(float(np.percentile(red_rates, 95)), 4)],
        },
        "projected_contamination_reduction_percent": {
            "label": "PROJECTED",
            "mean": round(float(np.mean(reductions)), 2),
            "range_90_ci": [round(float(np.percentile(reductions, 5)), 2), round(float(np.percentile(reductions, 95)), 2)],
        },
        "definition": (
            "A contamination risk event occurs when a multi-category collection event "
            "experiences point-of-generation missegregation or lacks workflow-tailored kit containment."
        ),
    }

    return results


def run_compliance_sensitivity_analysis(
    transactions_df: pd.DataFrame,
    redesign_recommendations: Dict[str, Any],
    bmw_config: Dict[str, Any],
    compliance_rates: Optional[List[float]] = None,
    n_runs: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """Computes contamination rates and projected reductions across varying compliance levels."""
    if compliance_rates is None:
        compliance_rates = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]

    rows = []
    for c in compliance_rates:
        res = run_simulation(
            transactions_df,
            redesign_recommendations,
            bmw_config,
            n_runs=n_runs,
            compliance_rate=c,
            random_seed=seed,
        )
        rows.append({
            "compliance_rate": c,
            "baseline_rate_mean": res["baseline_contamination_rate"]["mean"],
            "baseline_ci_low": res["baseline_contamination_rate"]["ci_90"][0],
            "baseline_ci_high": res["baseline_contamination_rate"]["ci_90"][1],
            "redesign_rate_mean": res["redesign_contamination_rate"]["mean"],
            "redesign_ci_low": res["redesign_contamination_rate"]["ci_90"][0],
            "redesign_ci_high": res["redesign_contamination_rate"]["ci_90"][1],
            "projected_reduction_mean": res["projected_contamination_reduction_percent"]["mean"],
            "projected_reduction_low": res["projected_contamination_reduction_percent"]["range_90_ci"][0],
            "projected_reduction_high": res["projected_contamination_reduction_percent"]["range_90_ci"][1],
        })

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate contamination risk events under baseline and redesign.")
    parser.add_argument("--transactions", type=str, default="data/raw/transactions_simulated.csv", help="Transactions CSV")
    parser.add_argument("--config", type=str, default="config/bmw_rules.yaml", help="BMW rules config")
    parser.add_argument("--redesign", type=str, default="data/processed/redesign_recommendations.json", help="Redesign JSON")
    parser.add_argument("--output-dir", type=str, default="data/processed", help="Output directory")
    parser.add_argument("--runs", type=int, default=500, help="Number of Monte Carlo runs")
    parser.add_argument("--compliance", type=float, default=0.75, help="Staff compliance rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    tx_path = project_root / args.transactions
    config_path = project_root / args.config
    redesign_path = project_root / args.redesign
    output_dir = project_root / args.output_dir

    with open(config_path, "r", encoding="utf-8") as f:
        bmw_cfg = yaml.safe_load(f)

    with open(redesign_path, "r", encoding="utf-8") as f:
        redesign_recoms = json.load(f)

    df, _ = load_transactions(tx_path)
    print(f"Loaded {len(df)} transactions for contamination simulation.")

    print(f"Running vectorized Monte Carlo simulation ({args.runs} runs, compliance={args.compliance*100:.0f}%)...")
    res = run_simulation(
        df,
        redesign_recoms,
        bmw_cfg,
        n_runs=args.runs,
        compliance_rate=args.compliance,
        random_seed=args.seed,
    )

    with open(output_dir / "simulation_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("Projected Contamination Reduction:")
    p_reduc = res["projected_contamination_reduction_percent"]
    print(f"  Mean: {p_reduc['mean']:.2f}% (90% CI: {p_reduc['range_90_ci'][0]:.2f}% - {p_reduc['range_90_ci'][1]:.2f}%) [PROJECTED]")

    print("Computing compliance sensitivity analysis across 60%-90% range...")
    sens_df = run_compliance_sensitivity_analysis(
        df,
        redesign_recoms,
        bmw_cfg,
        n_runs=100,
        seed=args.seed,
    )
    sens_df.to_csv(output_dir / "simulation_sensitivity.csv", index=False)
    print(f"Sensitivity data saved to {output_dir / 'simulation_sensitivity.csv'}")


if __name__ == "__main__":
    main()
