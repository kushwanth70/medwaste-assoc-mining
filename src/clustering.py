"""Department profiling, unsupervised clustering (KMeans, Hierarchical), PCA and shared kit proposals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from mining import extract_item_columns


def build_department_profile_matrix(encoded_df: pd.DataFrame) -> pd.DataFrame:
    """Computes department x category frequency profile matrix (mean presence of each category)."""
    item_cols = extract_item_columns(encoded_df)
    grouped = encoded_df.groupby("department")[item_cols].mean()
    return grouped


def find_optimal_kmeans(
    profile_matrix: pd.DataFrame,
    k_range: Tuple[int, int] = (2, 6),
    random_state: int = 42,
) -> Tuple[int, Dict[int, float], KMeans]:
    """Evaluates KMeans clustering across a range of k using silhouette analysis.

    Returns
    -------
    Tuple[int, Dict[int, float], KMeans]
        (best_k, silhouette_scores_dict, best_fitted_kmeans_model)
    """
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(profile_matrix.values)

    n_samples = len(profile_matrix)
    max_k = min(k_range[1], n_samples - 1)
    min_k = min(k_range[0], max_k)

    scores: Dict[int, float] = {}
    models: Dict[int, KMeans] = {}

    for k in range(min_k, max_k + 1):
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(scaled_data)
        # Check if more than 1 distinct cluster
        if len(set(labels)) > 1:
            score = float(silhouette_score(scaled_data, labels))
            scores[k] = round(score, 4)
            models[k] = km
        else:
            scores[k] = -1.0

    best_k = max(scores, key=lambda k: scores[k])
    best_model = models[best_k]

    return best_k, scores, best_model


def compute_hierarchical_clustering(
    profile_matrix: pd.DataFrame,
    method: str = "ward",
) -> np.ndarray:
    """Computes linkage matrix for hierarchical agglomerative clustering."""
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(profile_matrix.values)
    Z = linkage(scaled_data, method=method)
    return Z


def compute_pca_projection(
    profile_matrix: pd.DataFrame,
    n_components: int = 2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, List[float]]:
    """Projects department profiles onto 2D PCA space."""
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(profile_matrix.values)

    pca = PCA(n_components=n_components, random_state=random_state)
    coords = pca.fit_transform(scaled_data)
    variance_ratios = [round(float(v), 4) for v in pca.explained_variance_ratio_]

    pca_df = pd.DataFrame(
        coords,
        index=profile_matrix.index,
        columns=[f"PC{i+1}" for i in range(n_components)],
    ).reset_index()

    return pca_df, variance_ratios


def propose_shared_bin_kits(
    cluster_df: pd.DataFrame,
    profile_matrix: pd.DataFrame,
    bmw_config: Dict[str, Any],
) -> Dict[str, Any]:
    """Generates standardized shared bin-kit configurations per cluster."""
    category_to_bin = bmw_config["category_bin_mapping"]
    kit_proposals: Dict[str, Any] = {}

    for cluster_id in sorted(cluster_df["cluster"].unique()):
        depts_in_cluster = cluster_df[cluster_df["cluster"] == cluster_id]["department"].tolist()
        cluster_profiles = profile_matrix.loc[depts_in_cluster]
        mean_usage = cluster_profiles.mean()

        # Identify categories with > 10% average occurrence in this cluster
        active_categories = mean_usage[mean_usage >= 0.10].index.tolist()

        # Map active categories to required bin colours
        required_bins = sorted(list({category_to_bin[cat] for cat in active_categories if cat in category_to_bin}))

        # If General or Yellow missing, ensure minimum safety
        if "General" not in required_bins:
            required_bins.append("General")

        kit_proposals[f"Cluster_{cluster_id}"] = {
            "departments": depts_in_cluster,
            "recommended_bins": required_bins,
            "bin_count": len(required_bins),
            "primary_waste_categories": active_categories,
            "design_rationale": (
                f"Cluster {cluster_id} encompasses {', '.join(depts_in_cluster)}. "
                f"Standardizes on a {len(required_bins)}-bin kit ({', '.join(required_bins)}) "
                f"capturing all frequent categories (>10% co-occurrence rate)."
            ),
        }

    return kit_proposals


def cluster_pipeline(
    encoded_df: pd.DataFrame,
    bmw_config: Dict[str, Any],
    output_dir: Path,
) -> Dict[str, Any]:
    """End-to-end clustering pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Profile matrix
    profile_matrix = build_department_profile_matrix(encoded_df)
    profile_matrix.to_csv(output_dir / "department_profile_matrix.csv")

    # 2. KMeans
    best_k, silhouette_scores, km_model = find_optimal_kmeans(profile_matrix)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(profile_matrix.values)
    labels = km_model.predict(scaled)

    # 3. PCA
    pca_df, explained_var = compute_pca_projection(profile_matrix)
    pca_df["cluster"] = labels

    pca_df.to_csv(output_dir / "department_pca_clusters.csv", index=False)

    # 4. Propose Kits
    kits = propose_shared_bin_kits(pca_df, profile_matrix, bmw_config)
    with open(output_dir / "shared_bin_kits.json", "w", encoding="utf-8") as f:
        json.dump(kits, f, indent=2)

    clustering_summary = {
        "best_k": best_k,
        "silhouette_scores": silhouette_scores,
        "pca_explained_variance_ratio": explained_var,
        "departments": dict(zip(pca_df["department"], [int(c) for c in pca_df["cluster"]])),
        "kits": kits,
    }

    with open(output_dir / "clustering_summary.json", "w", encoding="utf-8") as f:
        json.dump(clustering_summary, f, indent=2)

    print(f"Optimal clusters found: k={best_k} (silhouette={silhouette_scores.get(best_k, 0):.4f})")
    print(f"PCA Explained Variance: {explained_var} (Total: {sum(explained_var)*100:.1f}%)")

    return clustering_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Cluster departments by waste profile and generate kit designs.")
    parser.add_argument("--baskets", type=str, default="data/processed/baskets.parquet", help="Baskets Parquet path")
    parser.add_argument("--config", type=str, default="config/bmw_rules.yaml", help="BMW rules config")
    parser.add_argument("--output-dir", type=str, default="data/processed", help="Output directory")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    baskets_path = project_root / args.baskets
    config_path = project_root / args.config
    output_dir = project_root / args.output_dir

    with open(config_path, "r", encoding="utf-8") as f:
        bmw_cfg = yaml.safe_load(f)

    encoded_df = pd.read_parquet(baskets_path)
    cluster_pipeline(encoded_df, bmw_cfg, output_dir)
    print("Clustering pipeline complete.")


if __name__ == "__main__":
    main()
