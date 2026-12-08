"""Synthetic transaction data generator calibrated to hospital department profiles.

NOTICE: All generated data is SIMULATED for academic research in unsupervised learning.
Calibrated to BMWM Rules 2016 and WHO Healthcare Waste Management guidelines.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import pandas as pd
import yaml


class TransactionGenerator:
    """Generates synthetic medical waste collection transactions with planted co-occurrences."""

    def __init__(self, departments_config_path: Path, bmw_rules_path: Path, random_seed: int = 42) -> None:
        self.random_seed = random_seed
        self.rng = np.random.default_rng(random_seed)

        with open(departments_config_path, "r", encoding="utf-8") as f:
            self.dept_config: Dict[str, Any] = yaml.safe_load(f)

        with open(bmw_rules_path, "r", encoding="utf-8") as f:
            self.bmw_config: Dict[str, Any] = yaml.safe_load(f)

        self.departments = self.dept_config["departments"]
        self.categories = list(self.bmw_config["category_bin_mapping"].keys())
        self.total_txns: int = self.dept_config.get("meta", {}).get("total_transactions", 30000)
        self.noise_fraction: float = self.dept_config.get("meta", {}).get("noise_fraction", 0.10)

    def _sample_department(self) -> str:
        dept_names = list(self.departments.keys())
        weights = [self.departments[d]["weight"] for d in dept_names]
        weights = np.array(weights) / sum(weights)
        return str(self.rng.choice(dept_names, p=weights))

    def _sample_shift(self, dept: str) -> str:
        shifts = ["morning", "afternoon", "night"]
        multipliers = self.departments[dept].get("shift_multipliers", {"morning": 1.0, "afternoon": 1.0, "night": 1.0})
        weights = np.array([multipliers.get(s, 1.0) for s in shifts], dtype=float)
        weights /= weights.sum()
        return str(self.rng.choice(shifts, p=weights))

    def _sample_items_for_dept(self, dept: str, is_noise: bool) -> List[str]:
        if is_noise:
            # Random uniform draw between 1 and 6 categories
            n_items = int(self.rng.integers(1, 7))
            selected = self.rng.choice(self.categories, size=n_items, replace=False)
            return sorted(list(selected))

        dept_info = self.departments[dept]
        probs = dept_info["category_probabilities"]

        selected: Set[str] = set()

        # Check each category with its baseline marginal probability
        for cat, p in probs.items():
            if self.rng.random() < p:
                selected.add(cat)

        # Plant hidden co-occurrence patterns with their boost probability
        for pattern in dept_info.get("hidden_patterns", []):
            pattern_items = pattern["items"]
            boost = pattern.get("boost_factor", 2.0)
            # Probability of injecting the complete bundle
            injection_prob = min(0.85, 0.30 * boost)
            if self.rng.random() < injection_prob:
                for item in pattern_items:
                    selected.add(item)

        # Ensure basket has at least 1 item
        if not selected:
            # Fall back to the most probable item for that department
            best_cat = max(probs.items(), key=lambda kv: kv[1])[0]
            selected.add(best_cat)

        return sorted(list(selected))

    def generate(self, n_rows: Optional[int] = None) -> pd.DataFrame:
        """Generates the full synthetic transaction dataset."""
        n = n_rows or self.total_txns
        records: List[Dict[str, Any]] = []

        base_time = datetime(2026, 1, 1, 6, 0, 0)

        for i in range(1, n + 1):
            txn_id = f"TXN_{i:06d}"
            dept = self._sample_department()
            shift = self._sample_shift(dept)

            # Shift base timestamp across a realistic 90-day simulation window
            day_offset = int(self.rng.integers(0, 90))
            if shift == "morning":
                hour = int(self.rng.integers(6, 14))
            elif shift == "afternoon":
                hour = int(self.rng.integers(14, 22))
            else:
                hour = int(self.rng.choice([22, 23, 0, 1, 2, 3, 4, 5]))

            minute = int(self.rng.integers(0, 60))
            second = int(self.rng.integers(0, 60))
            timestamp = base_time + timedelta(days=day_offset, hours=hour, minutes=minute, seconds=second)

            is_noise = self.rng.random() < self.noise_fraction
            items = self._sample_items_for_dept(dept, is_noise=is_noise)

            # Bag count sampled proportionally to basket size with minimum of 1
            bag_count = max(1, int(np.ceil(len(items) / 2.0) + self.rng.choice([0, 1])))

            records.append({
                "txn_id": txn_id,
                "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "department": dept,
                "shift": shift,
                "items": "|".join(items),
                "bag_count": bag_count,
            })

        df = pd.DataFrame(records)
        return df

    def save_csv(self, df: pd.DataFrame, output_path: Path) -> None:
        """Saves generated dataset to CSV with explicit simulated header."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("# SIMULATED DATA - Bio-Medical Waste Association Mining Project\n")
            f.write("# Regulatory Basis: India BMWM Rules 2016 Schedule I; Calibrated to WHO 2014 & CPCB reports\n")
            df.to_csv(f, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic medical waste transactions.")
    parser.add_argument("--rows", type=int, default=30000, help="Number of transactions to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--config-dir", type=str, default="config", help="Path to config directory")
    parser.add_argument("--output", type=str, default="data/raw/transactions_simulated.csv", help="Output path")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    config_dir = project_root / args.config_dir
    output_path = project_root / args.output

    dept_cfg = config_dir / "departments.yaml"
    bmw_cfg = config_dir / "bmw_rules.yaml"

    print(f"Generating {args.rows} simulated transactions (seed={args.seed})...")
    generator = TransactionGenerator(dept_cfg, bmw_cfg, random_seed=args.seed)
    df = generator.generate(n_rows=args.rows)
    generator.save_csv(df, output_path)
    print(f"Saved {len(df)} transactions to {output_path}")


if __name__ == "__main__":
    main()
