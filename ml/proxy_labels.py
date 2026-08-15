"""
Extracts a proxy ("weak") ground-truth label from each product's title, based on the bag
type keyword it contains (Tote, Shoulder Bag, Crossbody, etc.).

Why we need this: your `category` field is useless for validation — every product was
scraped from the single "Women, Bags" collection, so it's identical for all 1,078 rows.
Without SOME external label, we can only evaluate clustering with internal metrics
(silhouette score etc.), which only tell you "these clusters are mathematically well-
separated," not "these clusters mean something a human would recognize." Proxy labels let
us also ask: "does our unsupervised clustering rediscover human-meaningful bag categories
without ever being told what they are?" — a much stronger validation story.

Honesty check built in: rows where no keyword matches get labeled "Unknown" and are
EXCLUDED from external-validation metrics (ARI/NMI) later, rather than silently
mislabeled — a wrong proxy label would corrupt the very thing we're using to validate.

Run standalone to sanity-check coverage:
    python ml/proxy_labels.py
"""
import logging
import re

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Ordered most-specific to most-generic — first match wins. This ordering matters:
# "Top Handle Bag" should not first match a looser "bag" pattern, so specific multi-word
# phrases are checked before generic single words.
BAG_TYPE_PATTERNS = [
    ("Crossbody", [r"crossbody"]),
    ("Clutch", [r"clutch"]),
    ("Bucket Bag", [r"bucket"]),
    ("Backpack", [r"backpack"]),
    ("Wallet/Pouch", [r"wallet", r"card holder", r"\bpouch\b"]),
    ("Tote", [r"\btote\b"]),
    ("Top Handle", [r"top handle", r"top handbag"]),
    ("Shoulder Bag", [r"shoulder bag", r"\bshoulder\b"]),
]


def classify_bag_type(title: str) -> str:
    """Return the first matching bag-type label, or 'Unknown' if nothing matches."""
    if not title or not isinstance(title, str):
        return "Unknown"
    title_lower = title.lower()
    for label, patterns in BAG_TYPE_PATTERNS:
        if any(re.search(p, title_lower) for p in patterns):
            return label
    return "Unknown"


def add_proxy_labels(df: pd.DataFrame, title_col: str = "title") -> pd.DataFrame:
    """Adds a 'proxy_type' column to the DataFrame. Pure function — no I/O."""
    df = df.copy()
    df["proxy_type"] = df[title_col].apply(classify_bag_type)
    return df


if __name__ == "__main__":
    # Standalone sanity check against your actual data — run this FIRST before building
    # anything else, to confirm coverage is high enough to be useful (if >40-50% of rows
    # come back "Unknown", the pattern list needs expanding based on what you're missing).
    import os
    from dotenv import load_dotenv
    from pymongo import MongoClient

    load_dotenv()
    client = MongoClient(os.getenv("MONGO_URI", "mongodb://localhost:27017"))
    db_name = os.getenv("MONGO_DB_NAME", "jwpei_pipeline")
    df = pd.DataFrame(list(client[db_name]["processed_products"].find({}, {"title": 1})))

    if df.empty:
        logger.error("No processed_products found. Run pipeline/clean_data.py first.")
    else:
        df = add_proxy_labels(df)
        counts = df["proxy_type"].value_counts()
        coverage = 1 - (counts.get("Unknown", 0) / len(df))

        logger.info("\n=== Proxy Label Coverage ===")
        logger.info("%s", counts.to_string())
        logger.info("\nCoverage (non-Unknown): %.1f%%", coverage * 100)

        if coverage < 0.6:
            logger.warning(
                "Coverage is below 60%% — inspect the 'Unknown' titles below and consider "
                "adding more keyword patterns to BAG_TYPE_PATTERNS before relying on this "
                "for cluster validation."
            )
            unknown_samples = df[df["proxy_type"] == "Unknown"]["title"].head(15).tolist()
            logger.info("Sample 'Unknown' titles:\n%s", "\n".join(unknown_samples))
