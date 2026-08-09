"""
Basic ML layer: groups products into clusters based on their description text + price,
using TF-IDF (text -> numbers) + KMeans (unsupervised grouping).

Why clustering instead of sentiment analysis: your scraped data has no reviews or ratings —
it's product catalog data (title, description, price, color, size). Clustering is the ML
technique that actually fits this data, and it's a legitimate, explainable portfolio project:
"I grouped ~X products into clusters based on description similarity and price, which could
power a 'customers who liked this also liked...' recommendation feature."

Run from the project root:
    python ml/cluster_products.py
"""
import logging
import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient, UpdateOne
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("MONGO_DB_NAME", "jwpei_pipeline")
PROCESSED_COLLECTION = "processed_products"

N_CLUSTERS = 8  # start here; tune based on how many distinct product "families" you actually have


def load_processed_products() -> pd.DataFrame:
    client = MongoClient(MONGO_URI)
    df = pd.DataFrame(list(client[DB_NAME][PROCESSED_COLLECTION].find({})))
    if df.empty:
        raise RuntimeError("No processed products found — run pipeline/clean_data.py first.")
    return df


def build_feature_matrix(df: pd.DataFrame):
    """
    Combine two feature types into one matrix:
      1. TF-IDF vectors from the product description (captures style/material/use-case similarity)
      2. Scaled price (captures price-tier similarity)
    We weight text more heavily than price since description is the richer signal, but price
    still matters — two bags with similar descriptions at very different price points probably
    shouldn't cluster identically (one might be a premium line, one a basic line).
    """
    text_data = df["description"].fillna("")
    vectorizer = TfidfVectorizer(max_features=300, stop_words="english", min_df=2)
    text_matrix = vectorizer.fit_transform(text_data).toarray()

    price_scaled = StandardScaler().fit_transform(df[["price"]].fillna(df["price"].median()))

    # Downweight price relative to text so clustering is driven mainly by product description
    combined = np.hstack([text_matrix, price_scaled * 0.5])
    return combined, vectorizer


def run_clustering(n_clusters: int = N_CLUSTERS) -> pd.DataFrame:
    df = load_processed_products()

    if len(df) < n_clusters:
        logger.warning(
            "Only %d products but asked for %d clusters — reducing to %d clusters.",
            len(df), n_clusters, max(2, len(df) // 2)
        )
        n_clusters = max(2, len(df) // 2)

    features, vectorizer = build_feature_matrix(df)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(features)

    # Show the top descriptive words per cluster — this is what you screenshot for your
    # README/resume portfolio ("Cluster 2: leather, crossbody, everyday...")
    terms = vectorizer.get_feature_names_out()
    logger.info("\n=== Cluster Summaries ===")
    for cluster_id in sorted(df["cluster"].unique()):
        cluster_center = kmeans.cluster_centers_[cluster_id][: len(terms)]
        top_term_idxs = cluster_center.argsort()[-8:][::-1]
        top_terms = [terms[i] for i in top_term_idxs]
        cluster_df = df[df["cluster"] == cluster_id]
        logger.info(
            "Cluster %d (%d products, avg price $%.2f): top terms = %s",
            cluster_id, len(cluster_df), cluster_df["price"].mean(), ", ".join(top_terms)
        )

    return df


def save_clusters_to_mongo(df: pd.DataFrame):
    client = MongoClient(MONGO_URI)
    collection = client[DB_NAME][PROCESSED_COLLECTION]
    ops = [
        UpdateOne({"product_url": row["product_url"]}, {"$set": {"cluster": int(row["cluster"])}})
        for _, row in df.iterrows()
    ]
    result = collection.bulk_write(ops, ordered=False)
    # matched_count = docs the filter found; modified_count = docs whose value actually changed
    # (MongoDB doesn't count a $set as "modified" if the new value equals the old one).
    # Logging both avoids the confusing "0 products" message when writes actually succeeded.
    logger.info(
        "Cluster label write: %d ops sent, %d matched, %d modified, %d upserted.",
        len(ops), result.matched_count, result.modified_count, result.upserted_count
    )
    if result.matched_count == 0:
        logger.error(
            "ZERO documents matched — this means 'product_url' values in this DataFrame don't "
            "match what's stored in MongoDB. Check for encoding issues or a wrong collection/DB."
        )


def save_cluster_summaries(df: pd.DataFrame, kmeans: KMeans, vectorizer: TfidfVectorizer):
    """
    Save one summary document per cluster (size, avg price, top descriptive terms) to its
    own collection. Saving this once here means the dashboard can read it instantly instead
    of re-running TF-IDF + KMeans every time someone opens the page.
    """
    client = MongoClient(MONGO_URI)
    summaries_collection = client[DB_NAME]["cluster_summaries"]

    terms = vectorizer.get_feature_names_out()
    summaries = []
    for cluster_id in sorted(df["cluster"].unique()):
        cluster_center = kmeans.cluster_centers_[cluster_id][: len(terms)]
        top_term_idxs = cluster_center.argsort()[-10:][::-1]
        top_terms = [terms[i] for i in top_term_idxs]
        cluster_df = df[df["cluster"] == cluster_id]

        summaries.append({
            "cluster": int(cluster_id),
            "product_count": int(len(cluster_df)),
            "avg_price": float(cluster_df["price"].mean()),
            "min_price": float(cluster_df["price"].min()),
            "max_price": float(cluster_df["price"].max()),
            "top_terms": top_terms,
            "top_colors": cluster_df["color"].value_counts().head(5).to_dict(),
        })

    summaries_collection.delete_many({})  # clear old summaries before writing fresh ones
    summaries_collection.insert_many(summaries)
    logger.info("Saved %d cluster summaries to 'cluster_summaries'.", len(summaries))


if __name__ == "__main__":
    df = load_processed_products()

    n_clusters = N_CLUSTERS
    if len(df) < n_clusters:
        n_clusters = max(2, len(df) // 2)

    features, vectorizer = build_feature_matrix(df)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(features)

    terms = vectorizer.get_feature_names_out()
    logger.info("\n=== Cluster Summaries ===")
    for cluster_id in sorted(df["cluster"].unique()):
        cluster_center = kmeans.cluster_centers_[cluster_id][: len(terms)]
        top_term_idxs = cluster_center.argsort()[-8:][::-1]
        top_terms = [terms[i] for i in top_term_idxs]
        cluster_df = df[df["cluster"] == cluster_id]
        logger.info(
            "Cluster %d (%d products, avg price $%.2f): top terms = %s",
            cluster_id, len(cluster_df), cluster_df["price"].mean(), ", ".join(top_terms)
        )

    save_clusters_to_mongo(df)
    save_cluster_summaries(df, kmeans, vectorizer)