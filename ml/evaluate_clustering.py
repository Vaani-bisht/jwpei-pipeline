"""
The core evaluation study. For each combination of:
    - feature representation (tfidf / embeddings / embeddings_price)
    - clustering algorithm (KMeans / Agglomerative / GaussianMixture / HDBSCAN)
    - k (number of clusters, where applicable — HDBSCAN determines its own cluster count)

...we compute:
    INTERNAL metrics (don't need any ground truth):
        - Silhouette score       (higher is better, range -1 to 1)
        - Davies-Bouldin index   (lower is better)
        - Calinski-Harabasz      (higher is better)
    EXTERNAL metrics (compared against the title-derived proxy labels):
        - Adjusted Rand Index    (higher is better, 0 = random, 1 = perfect agreement)
        - Normalized Mutual Info (higher is better, 0 = no shared info, 1 = identical)

Results are saved to MongoDB (`evaluation_results` collection) and as a CSV in reports/,
plus a comparison plot. This is deliberately NOT folded into cluster_products.py — that
script produces your PRODUCTION clustering; this one is the EXPERIMENT that justifies the
choices made there. Keeping them separate means you can point to this file specifically
in your report/viva as "the evidence," distinct from "the deployed pipeline."

Run from the project root:
    python ml/evaluate_clustering.py

Takes several minutes on first run (embedding encoding); fast on subsequent runs (cached).
"""
import logging
import os
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient
from sklearn.cluster import KMeans, AgglomerativeClustering, HDBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, calinski_harabasz_score,
    adjusted_rand_score, normalized_mutual_info_score,
)

from ml.proxy_labels import add_proxy_labels
from ml.feature_builders import FEATURE_BUILDERS

load_dotenv()
warnings.filterwarnings("ignore", category=UserWarning)  # sklearn convergence chatter

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("MONGO_DB_NAME", "jwpei_pipeline")

K_VALUES = [3, 4, 5, 6, 7, 8, 9, 10, 12, 15]  # tested range for k-based algorithms
N_BOOTSTRAPS = 15  # for the stability test


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    client = MongoClient(MONGO_URI)
    df = pd.DataFrame(list(client[DB_NAME]["processed_products"].find({})))
    if df.empty:
        raise RuntimeError("No processed_products found — run pipeline/clean_data.py first.")
    df = add_proxy_labels(df)
    return df


# ---------------------------------------------------------------------------
# Metric computation (with honest guards — some metrics are undefined in edge cases)
# ---------------------------------------------------------------------------
def compute_internal_metrics(features: np.ndarray, labels: np.ndarray) -> dict:
    """Internal metrics need at least 2 distinct clusters and fewer clusters than samples.
    HDBSCAN can return -1 for 'noise' points and sometimes only 1 real cluster — guard
    against that rather than letting sklearn throw and crash the whole run."""
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    if n_clusters < 2 or n_clusters >= len(labels):
        return {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None}

    # Exclude HDBSCAN noise points (-1) from internal metric computation — they're not
    # assigned to any cluster, so including them would distort "cluster quality" scores.
    mask = labels != -1
    if mask.sum() < 2:
        return {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None}

    return {
        "silhouette": float(silhouette_score(features[mask], labels[mask])),
        "davies_bouldin": float(davies_bouldin_score(features[mask], labels[mask])),
        "calinski_harabasz": float(calinski_harabasz_score(features[mask], labels[mask])),
    }


def compute_external_metrics(labels: np.ndarray, proxy_labels: pd.Series) -> dict:
    """Compare cluster assignments against title-derived proxy labels. Rows with
    'Unknown' proxy labels are excluded — an unlabeled row provides no evidence either
    way, and including it would silently bias the metric toward whatever 'Unknown' rows
    happen to cluster with."""
    known_mask = (proxy_labels != "Unknown").values
    if known_mask.sum() < 10:
        return {"ari": None, "nmi": None, "n_labeled": int(known_mask.sum())}

    return {
        "ari": float(adjusted_rand_score(proxy_labels[known_mask], labels[known_mask])),
        "nmi": float(normalized_mutual_info_score(proxy_labels[known_mask], labels[known_mask])),
        "n_labeled": int(known_mask.sum()),
    }


# ---------------------------------------------------------------------------
# Algorithm runners
# ---------------------------------------------------------------------------
def run_kmeans(features, k):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    return model.fit_predict(features), model


def run_agglomerative(features, k):
    model = AgglomerativeClustering(n_clusters=k)
    return model.fit_predict(features), model


def run_gmm(features, k):
    model = GaussianMixture(n_components=k, random_state=42, n_init=3)
    return model.fit_predict(features), model


def run_hdbscan(features, k=None):
    # HDBSCAN determines its own cluster count from density — k is ignored, included in
    # the function signature only so it fits the same calling convention as the others.
    model = HDBSCAN(min_cluster_size=15)
    return model.fit_predict(features), model


ALGORITHMS = {
    "KMeans": {"fn": run_kmeans, "needs_k": True, "supports_predict": True},
    "Agglomerative": {"fn": run_agglomerative, "needs_k": True, "supports_predict": False},
    "GaussianMixture": {"fn": run_gmm, "needs_k": True, "supports_predict": True},
    "HDBSCAN": {"fn": run_hdbscan, "needs_k": False, "supports_predict": False},
}


# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------
def run_full_experiment(df: pd.DataFrame) -> pd.DataFrame:
    results = []

    for rep_name, builder in FEATURE_BUILDERS.items():
        logger.info("\n--- Building feature representation: %s ---", rep_name)
        features = builder(df)

        for algo_name, algo_spec in ALGORITHMS.items():
            k_range = K_VALUES if algo_spec["needs_k"] else [None]  # HDBSCAN: one run only

            for k in k_range:
                try:
                    labels, _ = algo_spec["fn"](features, k) if k else algo_spec["fn"](features)
                except Exception as e:
                    logger.warning("Skipped %s/%s/k=%s due to error: %s", rep_name, algo_name, k, e)
                    continue

                internal = compute_internal_metrics(features, labels)
                external = compute_external_metrics(labels, df["proxy_type"])
                n_clusters_found = len(set(labels)) - (1 if -1 in labels else 0)

                row = {
                    "representation": rep_name,
                    "algorithm": algo_name,
                    "k_requested": k,
                    "n_clusters_found": n_clusters_found,
                    **internal,
                    **external,
                }
                results.append(row)
                logger.info(
                    "%-18s %-16s k=%-4s silhouette=%s  ari=%s",
                    rep_name, algo_name, k,
                    f"{internal['silhouette']:.3f}" if internal["silhouette"] else "N/A",
                    f"{external['ari']:.3f}" if external["ari"] else "N/A",
                )

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Stability test — bootstrap resampling (only for algorithms that support .predict()
# on new/unseen points; Agglomerative and HDBSCAN don't, so they're excluded here and
# that limitation is stated explicitly rather than faked)
# ---------------------------------------------------------------------------
def run_stability_test(features: np.ndarray, algo_name: str, k: int, n_bootstraps: int = N_BOOTSTRAPS) -> dict:
    """
    Measures how consistent cluster assignments are when we perturb the training data.
    High stability (mean pairwise ARI close to 1) means the clusters reflect real
    structure; low stability means they're sensitive to which exact products were
    sampled — i.e., somewhat arbitrary. We report this honestly either way.
    """
    if algo_name not in ("KMeans", "GaussianMixture"):
        return {"note": f"Stability test skipped — {algo_name} has no .predict() for held-out points."}

    n = len(features)
    all_labels = []

    rng = np.random.RandomState(42)
    for i in range(n_bootstraps):
        sample_idx = rng.choice(n, size=int(n * 0.8), replace=False)
        sample_features = features[sample_idx]

        if algo_name == "KMeans":
            model = KMeans(n_clusters=k, random_state=i, n_init=10).fit(sample_features)
        else:
            model = GaussianMixture(n_components=k, random_state=i, n_init=3).fit(sample_features)

        full_labels = model.predict(features)
        all_labels.append(full_labels)

    pairwise_aris = []
    for i in range(len(all_labels)):
        for j in range(i + 1, len(all_labels)):
            pairwise_aris.append(adjusted_rand_score(all_labels[i], all_labels[j]))

    return {
        "mean_pairwise_ari": float(np.mean(pairwise_aris)),
        "std_pairwise_ari": float(np.std(pairwise_aris)),
        "n_bootstrap_runs": n_bootstraps,
    }


# ---------------------------------------------------------------------------
# Save + report
# ---------------------------------------------------------------------------
def save_results(results_df: pd.DataFrame, stability_result: dict, best_config: dict):
    os.makedirs("reports", exist_ok=True)
    csv_path = "reports/clustering_evaluation_results.csv"
    results_df.to_csv(csv_path, index=False)
    logger.info("Saved full results table to %s", csv_path)

    client = MongoClient(MONGO_URI)
    client[DB_NAME]["evaluation_results"].insert_one({
        "run_at": datetime.now(timezone.utc),
        "best_config": best_config,
        "stability": stability_result,
        "n_experiments": len(results_df),
    })
    logger.info("Saved evaluation summary to MongoDB 'evaluation_results' collection.")


def plot_results(results_df: pd.DataFrame):
    import matplotlib.pyplot as plt

    os.makedirs("reports", exist_ok=True)
    k_based = results_df[results_df["k_requested"].notna()]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for (rep, algo), group in k_based.groupby(["representation", "algorithm"]):
        group = group.sort_values("k_requested")
        axes[0].plot(group["k_requested"], group["silhouette"], marker="o", label=f"{rep}/{algo}")
        axes[1].plot(group["k_requested"], group["ari"], marker="o", label=f"{rep}/{algo}")

    axes[0].set_xlabel("k"); axes[0].set_ylabel("Silhouette Score"); axes[0].set_title("Internal Quality vs k")
    axes[1].set_xlabel("k"); axes[1].set_ylabel("Adjusted Rand Index"); axes[1].set_title("Agreement with Proxy Labels vs k")
    axes[0].legend(fontsize=7); axes[1].legend(fontsize=7)
    plt.tight_layout()

    plot_path = "reports/clustering_evaluation_plot.png"
    plt.savefig(plot_path, dpi=150)
    logger.info("Saved comparison plot to %s", plot_path)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    df = load_data()
    logger.info("Loaded %d products. Proxy label coverage: %.1f%%",
                len(df), (df["proxy_type"] != "Unknown").mean() * 100)

    results_df = run_full_experiment(df)

    # Pick "best config" using ARI as the primary criterion, not silhouette alone.
    # Rationale: silhouette only measures mathematical tightness — HDBSCAN can score
    # very high by collapsing everything into 2 giant clusters, which is tight but
    # meaningless. ARI measures agreement with real bag-type categories, which is what
    # we actually care about for a USABLE production clustering. We also require:
    #   - at least 3 clusters found (rules out degenerate 1-2 cluster solutions)
    #   - the algorithm supports .predict() (KMeans/GaussianMixture only) so the
    #     stability test can actually run on it afterward
    valid = results_df.dropna(subset=["silhouette", "ari"])
    valid = valid[
        (valid["n_clusters_found"] >= 3)
        & (valid["algorithm"].isin(["KMeans", "GaussianMixture"]))
    ]

    if not valid.empty:
        best_row = valid.loc[valid["ari"].idxmax()]
        best_config = best_row.to_dict()
        logger.info("\n=== Best configuration by Adjusted Rand Index (ARI) ===\n%s", best_row)

        features = FEATURE_BUILDERS[best_config["representation"]](df)
        stability = run_stability_test(
            features, best_config["algorithm"], int(best_config["k_requested"])
        )
        logger.info("\n=== Stability test ===\n%s", stability)
    else:
        best_config = {}
        stability = {"note": "No valid KMeans/GaussianMixture configuration found."}

    save_results(results_df, stability, best_config)
    plot_results(results_df)