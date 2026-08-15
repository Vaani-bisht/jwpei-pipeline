"""
PRODUCTION clustering script — this is what actually runs to generate the clusters shown
in the live dashboard.

CONFIGURATION CHANGE (evidence-based): earlier versions of this script used TF-IDF + KMeans
with an eyeballed k=5, then k=8. We since ran a systematic evaluation (see
ml/evaluate_clustering.py and reports/clustering_evaluation_results.csv) comparing 3 feature
representations x 4 algorithms x 10 values of k, validated against title-derived proxy labels.
Result: sentence embeddings + Gaussian Mixture (k=9) achieved an Adjusted Rand Index of 0.323
against TF-IDF's best of 0.107 — roughly 3x better at recovering real bag-type structure —
with moderate bootstrap stability (mean pairwise ARI = 0.497, 15 resamples). This script now
uses that evidence-backed configuration instead of the original hand-picked one.

DESIGN NOTE — why we still use TF-IDF for anything: Gaussian Mixture on embeddings produces
better CLUSTER ASSIGNMENTS, but a GMM's cluster means live in 384-dimensional embedding space,
which isn't human-readable. So we decouple two separate jobs:
  1. ASSIGNING products to clusters      -> embeddings + Gaussian Mixture (the validated choice)
  2. DESCRIBING each cluster in English  -> a post-hoc TF-IDF pass, run only for interpretability,
                                             computing which words are most distinctive of each
                                             cluster's descriptions (not used for the clustering
                                             decision itself)

Run from the project root:
    python -m ml.cluster_products
"""
import logging
import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient, UpdateOne
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.mixture import GaussianMixture

from ml.feature_builders import build_embedding_features

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("MONGO_DB_NAME", "jwpei_pipeline")
PROCESSED_COLLECTION = "processed_products"

# Evidence-based choice — see docstring above and reports/clustering_evaluation_results.csv
N_CLUSTERS = 9
ALGORITHM_NAME = "GaussianMixture (embeddings)"


def load_processed_products() -> pd.DataFrame:
    client = MongoClient(MONGO_URI)
    df = pd.DataFrame(list(client[DB_NAME][PROCESSED_COLLECTION].find({})))
    if df.empty:
        raise RuntimeError("No processed products found — run pipeline/clean_data.py first.")
    return df


def assign_clusters(df: pd.DataFrame, n_clusters: int = N_CLUSTERS) -> pd.DataFrame:
    """The validated clustering step: sentence embeddings + Gaussian Mixture."""
    if len(df) < n_clusters:
        logger.warning(
            "Only %d products but asked for %d clusters — reducing to %d.",
            len(df), n_clusters, max(2, len(df) // 2)
        )
        n_clusters = max(2, len(df) // 2)

    embeddings = build_embedding_features(df)
    gmm = GaussianMixture(n_components=n_clusters, random_state=42, n_init=3)
    df = df.copy()
    df["cluster"] = gmm.fit_predict(embeddings)
    return df


def compute_top_terms_per_cluster(df: pd.DataFrame, top_n: int = 10) -> dict:
    """
    Post-hoc interpretability pass — NOT used for clustering itself (see module docstring).
    For each cluster, finds the words with the highest MEAN TF-IDF score among that
    cluster's descriptions, which surfaces terms that are both frequent and distinctive
    for that group (standard TF-IDF weighting handles the 'distinctive' part automatically —
    words common to ALL clusters get down-weighted).
    """
    text_data = df["description"].fillna("")
    vectorizer = TfidfVectorizer(max_features=300, stop_words="english", min_df=2)
    tfidf_matrix = vectorizer.fit_transform(text_data).toarray()
    terms = vectorizer.get_feature_names_out()

    top_terms_by_cluster = {}
    for cluster_id in sorted(df["cluster"].unique()):
        mask = (df["cluster"] == cluster_id).values
        mean_tfidf = tfidf_matrix[mask].mean(axis=0)
        top_idxs = mean_tfidf.argsort()[-top_n:][::-1]
        top_terms_by_cluster[int(cluster_id)] = [terms[i] for i in top_idxs]

    return top_terms_by_cluster


def save_clusters_to_mongo(df: pd.DataFrame):
    client = MongoClient(MONGO_URI)
    collection = client[DB_NAME][PROCESSED_COLLECTION]
    ops = [
        UpdateOne({"product_url": row["product_url"]}, {"$set": {"cluster": int(row["cluster"])}})
        for _, row in df.iterrows()
    ]
    result = collection.bulk_write(ops, ordered=False)
    logger.info(
        "Cluster label write: %d ops sent, %d matched, %d modified, %d upserted.",
        len(ops), result.matched_count, result.modified_count, result.upserted_count
    )
    if result.matched_count == 0:
        logger.error(
            "ZERO documents matched — 'product_url' values in this DataFrame don't match "
            "what's stored in MongoDB. Check for a wrong collection/DB or encoding issue."
        )


def save_cluster_summaries(df: pd.DataFrame, top_terms_by_cluster: dict):
    """Save one summary document per cluster to its own collection, so the dashboard reads
    instantly instead of recomputing embeddings + GMM + TF-IDF on every page load."""
    client = MongoClient(MONGO_URI)
    summaries_collection = client[DB_NAME]["cluster_summaries"]

    summaries = []
    for cluster_id in sorted(df["cluster"].unique()):
        cluster_df = df[df["cluster"] == cluster_id]
        summaries.append({
            "cluster": int(cluster_id),
            "product_count": int(len(cluster_df)),
            "avg_price": float(cluster_df["price"].mean()),
            "min_price": float(cluster_df["price"].min()),
            "max_price": float(cluster_df["price"].max()),
            "top_terms": top_terms_by_cluster.get(int(cluster_id), []),
            "top_colors": cluster_df["color"].value_counts().head(5).to_dict(),
            "algorithm": ALGORITHM_NAME,
        })

    summaries_collection.delete_many({})
    summaries_collection.insert_many(summaries)
    logger.info("Saved %d cluster summaries to 'cluster_summaries'.", len(summaries))


if __name__ == "__main__":
    df = load_processed_products()
    df = assign_clusters(df)
    top_terms_by_cluster = compute_top_terms_per_cluster(df)

    logger.info("\n=== Cluster Summaries (%s, k=%d) ===", ALGORITHM_NAME, N_CLUSTERS)
    for cluster_id in sorted(df["cluster"].unique()):
        cluster_df = df[df["cluster"] == cluster_id]
        terms = top_terms_by_cluster[cluster_id]
        logger.info(
            "Cluster %d (%d products, avg price $%.2f): top terms = %s",
            cluster_id, len(cluster_df), cluster_df["price"].mean(), ", ".join(terms)
        )

    save_clusters_to_mongo(df)
    save_cluster_summaries(df, top_terms_by_cluster)