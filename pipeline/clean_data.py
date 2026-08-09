"""
Pulls raw_products from MongoDB, cleans it, writes to processed_products.

Kept as two functions on purpose:
  - clean_dataframe(): pure pandas transformation, no database code — you can unit test
    this with a plain DataFrame, no MongoDB required.
  - run_cleaning_pipeline(): the thin I/O wrapper that actually talks to Mongo.
This split is a small thing but it's exactly what interviewers mean by "testable code."

Run from the project root:
    python pipeline/clean_data.py
"""
import logging
import os
from datetime import datetime, timezone

import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient, UpdateOne

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("MONGO_DB_NAME", "jwpei_pipeline")
RAW_COLLECTION = "raw_products"
PROCESSED_COLLECTION = "processed_products"


def _parse_size_field(size_str: str) -> dict:
    """
    Your Size field looks like: 'S;M;LOutofStock' or 'OS' (one-size).
    Turn it into something usable: a list of available sizes + a list of out-of-stock sizes.
    """
    if not size_str or size_str == "OS":
        return {"available_sizes": [], "sold_out_sizes": [], "one_size": size_str == "OS"}

    available, sold_out = [], []
    for part in size_str.split(";"):
        part = part.strip()
        if not part:
            continue
        if part.endswith("OutofStock"):
            sold_out.append(part.replace("OutofStock", ""))
        else:
            available.append(part)

    return {"available_sizes": available, "sold_out_sizes": sold_out, "one_size": False}


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Pure transformation — no I/O. Takes the raw DataFrame, returns a cleaned one."""
    if df.empty:
        return df

    df = df.copy()

    # Price: should already be numeric from the loader, but re-coerce defensively in case
    # this DataFrame came from somewhere else (e.g. a direct CSV read).
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    before = len(df)
    df = df[df["price"].notna() & (df["price"] > 0)]
    dropped = before - len(df)
    if dropped:
        logger.warning("Dropped %d rows with missing/zero price", dropped)

    # Color/Category/Vendor: fill genuinely missing text fields with an explicit
    # "Unknown" rather than leaving NaN, which breaks grouping/filtering downstream.
    for col in ["color", "category", "vendor"]:
        if col in df.columns:
            df[col] = df[col].fillna("").replace("", "Unknown")

    # Size: parse the semicolon-encoded field into structured available/sold-out lists
    size_parsed = df["size"].fillna("").apply(_parse_size_field)
    df["available_sizes"] = size_parsed.apply(lambda d: d["available_sizes"])
    df["sold_out_sizes"] = size_parsed.apply(lambda d: d["sold_out_sizes"])
    df["is_one_size"] = size_parsed.apply(lambda d: d["one_size"])
    df["in_stock_any_size"] = df["available_sizes"].apply(len) > 0

    # Image links: split the semicolon-joined string into an actual list
    df["image_links_list"] = df["image_links"].fillna("").apply(
        lambda s: [url for url in s.split(";") if url]
    )

    # Description: strip, and add a length column — useful later for the ML step and for
    # spotting products where scraping silently returned a near-empty description.
    df["description"] = df["description"].fillna("").str.strip()
    df["description_length"] = df["description"].str.len()

    # Dedup: keep the most recently loaded record per product_url in case of re-runs
    if "loaded_at" in df.columns:
        df["loaded_at"] = pd.to_datetime(df["loaded_at"], utc=True, errors="coerce")
        df = df.sort_values("loaded_at").drop_duplicates(subset=["product_url"], keep="last")

    df["cleaned_at"] = datetime.now(timezone.utc)
    return df.reset_index(drop=True)


def run_cleaning_pipeline() -> int:
    client = MongoClient(MONGO_URI)
    raw_df = pd.DataFrame(list(client[DB_NAME][RAW_COLLECTION].find({})))

    if raw_df.empty:
        logger.info("No raw records found — run mongo_loader.py first.")
        return 0

    cleaned_df = clean_dataframe(raw_df)
    if cleaned_df.empty:
        logger.warning("Everything was dropped during cleaning — check the raw data quality.")
        return 0

    records = cleaned_df.drop(columns=["_id"], errors="ignore").to_dict("records")
    ops = [
        UpdateOne({"product_url": r["product_url"]}, {"$set": r}, upsert=True)
        for r in records
    ]
    result = client[DB_NAME][PROCESSED_COLLECTION].bulk_write(ops, ordered=False)
    n_written = result.upserted_count + result.modified_count
    logger.info("Wrote %d cleaned products to '%s'", n_written, PROCESSED_COLLECTION)
    return n_written


if __name__ == "__main__":
    run_cleaning_pipeline()
