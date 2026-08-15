"""
Builds three different feature representations from the same product data, so we can
compare which one produces better clusters — this comparison IS the research contribution.

  1. TF-IDF        — what cluster_products.py already uses (sparse, word-frequency based)
  2. Embeddings     — dense sentence embeddings from a pretrained transformer (captures
                       semantic meaning, not just word overlap — "vegan leather" and
                       "faux leather" would sit closer together than TF-IDF could manage)
  3. Embeddings+price — embeddings combined with scaled price (same weighting approach
                       as your existing cluster_products.py, kept consistent)

Embeddings are CACHED to disk (data/embeddings_cache.npy) because encoding 1,000+ products
takes real time and there's no reason to redo it every experiment run — cache invalidates
automatically if the product count changes.
"""
import logging
import os

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

EMBEDDING_CACHE_PATH = "data/embeddings_cache.npy"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # small, fast, well-regarded general-purpose model


def build_tfidf_features(df: pd.DataFrame, max_features: int = 300):
    text_data = df["description"].fillna("")
    vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english", min_df=2)
    matrix = vectorizer.fit_transform(text_data).toarray()
    return matrix, vectorizer


def build_embedding_features(df: pd.DataFrame, use_cache: bool = True) -> np.ndarray:
    """
    Encodes title + description into dense sentence embeddings using a pretrained
    transformer (no fine-tuning — this is a legitimate, standard approach: using a strong
    pretrained encoder off-the-shelf, same as most real-world semantic search systems do).
    """
    if use_cache and os.path.exists(EMBEDDING_CACHE_PATH):
        cached = np.load(EMBEDDING_CACHE_PATH)
        if len(cached) == len(df):
            logger.info("Loaded cached embeddings for %d products.", len(df))
            return cached
        logger.info("Cache size mismatch (%d cached vs %d current) — recomputing.",
                     len(cached), len(df))

    from sentence_transformers import SentenceTransformer

    logger.info("Encoding %d products with '%s' (first run — this takes a minute)...",
                len(df), EMBEDDING_MODEL_NAME)
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    texts = (df["title"].fillna("") + ". " + df["description"].fillna("")).tolist()
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)

    os.makedirs(os.path.dirname(EMBEDDING_CACHE_PATH), exist_ok=True)
    np.save(EMBEDDING_CACHE_PATH, embeddings)
    logger.info("Cached embeddings to %s", EMBEDDING_CACHE_PATH)
    return embeddings


def build_embedding_price_features(df: pd.DataFrame, price_weight: float = 0.5) -> np.ndarray:
    """Embeddings combined with scaled price — mirrors the weighting approach already
    used in cluster_products.py, kept consistent so comparisons are fair."""
    embeddings = build_embedding_features(df)
    price_scaled = StandardScaler().fit_transform(df[["price"]].fillna(df["price"].median()))
    return np.hstack([embeddings, price_scaled * price_weight])


FEATURE_BUILDERS = {
    "tfidf": lambda df: build_tfidf_features(df)[0],
    "embeddings": build_embedding_features,
    "embeddings_price": build_embedding_price_features,
}
