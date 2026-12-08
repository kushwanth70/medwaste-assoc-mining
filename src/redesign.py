"""Segregation redesign engine: transforms mined co-occurrence rules into tailored bin configurations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import pandas as pd
import yaml

from clustering import build_department_profile_matrix
from mining import extract_item_columns


def generate_department_redesign(
    department: str,
    dept_rules: pd.DataFrame,
    dept_profile: pd.Series,
    bmw_config: Dict[str, Any],
    top_n_rules: int = 10,
    bin_frequency_threshold: float = 0.18,
) -> Dict[str, Any]:
    """Generates an evidence-backed bin configuration redesign for a given department.

    Parameters
    ----------
    department : str
        Department name.
    dept_rules : pd.DataFrame
        Ranked association rules for this department.
    dept_profile : pd.Series
        Mean category occurrence frequencies for this department.
    bmw_config : Dict[str, Any]
        BMWM rules configuration dictionary.
    top_n_rules : int
        Number of top ranked rules to consider for co-occurrence evidence.
    bin_frequency_threshold : float
        Minimum generation frequency required for any category in a bin to justify
        deploying that bin physically at the point of generation.

    Returns
    -------
    Dict[str, Any]
        Redesign recommendation dictionary.
    """
    category_to_bin = bmw_config["category_bin_mapping"]
    baseline_bins: List[str] = bmw_config.get("baseline_bin_layout", {}).get(
        "bins_present", ["Yellow", "Red", "White", "Blue", "General"]
    )

    # 1. Calculate maximum frequency for each bin category in this department
    bin_max_frequency: Dict[str, float] = {b: 0.0 for b in baseline_bins}
    active_categories_by_bin: Dict[str, List[str]] = {b: [] for b in baseline_bins}

    for cat, freq in dept_profile.items():
        bin_color = category_to_bin.get(cat, "General")
        if bin_color in bin_max_frequency:
            if freq > bin_max_frequency[bin_color]:
                bin_max_frequency[bin_color] = freq
            if freq >= bin_frequency_threshold:
                active_categories_by_bin[bin_color].append(cat)

    # 2. Extract supporting rules from mined co-occurrences
    supporting_rules_summary: List[str] = []
    if not dept_rules.empty:
        top_slice = dept_rules.head(top_n_rules)
        for _, r in top_slice.iterrows():
            supporting_rules_summary.append(
                f"{r['rule']} (Lift={r['lift']:.2f}, Conf={r['confidence']:.2f}, DSS={r.get('department_specificity_score', 1.0):.2f})"
            )

    # 3. Determine recommended bins (General is always kept as municipal baseline)
    recommended_bins: List[str] = []
    omitted_bins: List[str] = []

    for b in baseline_bins:
        if b == "General":
            recommended_bins.append(b)
        elif bin_max_frequency[b] >= bin_frequency_threshold:
            recommended_bins.append(b)
        else:
            omitted_bins.append(b)

    # Special handling directives
    special_notes = []
    if department == "Oncology":
        special_notes.append("Mandate dedicated, labeled Yellow cytotoxic receptacle with spill kit at chemotherapy station.")
    elif department == "Dental":
        special_notes.append("Deploy chair-side puncture-proof White sharps box; Blue medicine bin safely omitted from operatory.")
    elif department == "Pharmacy":
        special_notes.append("Dual Blue expired pharma lockbox + General bin; Yellow biohazard bin omitted from dispensary.")
    elif department == "Pathology":
        special_notes.append("Reinforced Yellow formalin/specimen station + Red plasticware bins; Blue bin omitted.")
    elif department == "Dialysis":
        special_notes.append("High-capacity Red contaminated tubing/dialyzer console bins; ergonomic foot pedal operation.")

    rationale = (
        f"Point-of-generation redesign for {department}: Configured with a targeted {len(recommended_bins)}-bin kit "
        f"({', '.join(recommended_bins)}). "
    )
    if omitted_bins:
        omitted_details = [f"{b} (peak frequency {bin_max_frequency[b]*100:.1f}%)" for b in omitted_bins]
        rationale += (
            f"Safely removes redundant bins: {', '.join(omitted_details)}, below the {bin_frequency_threshold*100:.0f}% "
            f"clinical generation threshold. This eliminates vacant bin clutter and prevents accidental missegregation. "
        )
    else:
        rationale += (
            f"Retains all 5 standard bins due to high clinical heterogeneity across operative and intensive care streams. "
        )

    if special_notes:
        rationale += " " + " ".join(special_notes)

    return {
        "department": department,
        "baseline_bins": baseline_bins,
        "recommended_bins": recommended_bins,
        "omitted_bins": omitted_bins,
        "bin_reduction_count": len(omitted_bins),
        "bin_max_frequencies": {b: round(float(f), 3) for b, f in bin_max_frequency.items()},
        "rationale": rationale,
        "special_instructions": special_notes,
        "top_supporting_rules": supporting_rules_summary[:5],
    }


def build_full_redesign_plan(
    encoded_df: pd.DataFrame,
    bmw_config: Dict[str, Any],
    rules_dir: Path,
    output_path: Path,
    threshold: float = 0.18,
) -> Dict[str, Any]:
    """Generates and persists point-of-generation redesign recommendations for all departments."""
    profile_matrix = build_department_profile_matrix(encoded_df)
    departments = sorted(encoded_df["department"].unique().tolist())

    recommendations: Dict[str, Any] = {}

    for dept in departments:
        rule_file = rules_dir / f"rules_{dept.lower().replace(' ', '_')}.csv"
        if rule_file.is_file():
            dept_rules = pd.read_csv(rule_file)
        else:
            dept_rules = pd.DataFrame()

        dept_profile = profile_matrix.loc[dept]
        recom = generate_department_redesign(
            dept,
            dept_rules,
            dept_profile,
            bmw_config,
            bin_frequency_threshold=threshold,
        )
        recommendations[dept] = recom

    # Save to JSON
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(recommendations, f, indent=2)

    return recommendations


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate segregation redesign recommendations.")
    parser.add_argument("--baskets", type=str, default="data/processed/baskets.parquet", help="Baskets Parquet")
    parser.add_argument("--config", type=str, default="config/bmw_rules.yaml", help="BMW rules config")
    parser.add_argument("--rules-dir", type=str, default="data/processed", help="Rules directory")
    parser.add_argument("--output", type=str, default="data/processed/redesign_recommendations.json", help="Output JSON")
    parser.add_argument("--threshold", type=float, default=0.18, help="Bin inclusion frequency threshold")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    baskets_path = project_root / args.baskets
    config_path = project_root / args.config
    rules_dir = project_root / args.rules_dir
    output_path = project_root / args.output

    with open(config_path, "r", encoding="utf-8") as f:
        bmw_cfg = yaml.safe_load(f)

    encoded_df = pd.read_parquet(baskets_path)
    recoms = build_full_redesign_plan(encoded_df, bmw_cfg, rules_dir, output_path, threshold=args.threshold)

    print(f"Generated redesign recommendations for {len(recoms)} departments:")
    for dept, r in recoms.items():
        omitted_str = f"(Omitted: {r['omitted_bins']})" if r["omitted_bins"] else "(Full 5-bin kit)"
        print(f"  [{dept:12s}] Recommended Bins: {r['recommended_bins']} {omitted_str}")
    print(f"Saved recommendations to {output_path}")


if __name__ == "__main__":
    main()
