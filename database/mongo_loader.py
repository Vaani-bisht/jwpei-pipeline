"""
Loads bags_scraped_data.csv (the exact output of step2_scrapper.py) into MongoDB.

Why a separate loader script instead of writing to Mongo directly inside step2_scrapper.py:
  - Your scraper stays runnable and testable completely on its own (just produces a CSV).
  - You can re-run the loader against the same CSV as many times as you want without
    re-scraping the website — useful while you're still debugging the Mongo/cleaning steps.
  - This mirrors a real production pattern: "extraction" and "loading" are separate,
    independently-failing stages.

Run this from the project root:
    python database/mongo_loader.py
"""
import csv
import logging
import os
from datetime import datetime, timezone
from functools import lru_cache

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError, field_validator
from pymongo import MongoClient, UpdateOne

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("MONGO_DB_NAME", "jwpei_pipeline")
RAW_COLLECTION = "raw_products"
QUARANTINE_COLLECTION = "quarantine_products"
CSV_PATH = os.getenv("SCRAPED_CSV_PATH", "data/bags_scraped_data.csv")


# ---------------------------------------------------------------------------
# 1. Validation schema — matches the EXACT columns step2_scrapper.py writes
# ---------------------------------------------------------------------------
class ProductRecord(BaseModel):
    product_url: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    handle: str
    color: str = ""
    sku: str = ""
    category: str = ""
    vendor: str = ""
    availability: bool
    price: float
    size: str = ""
    image_url: str = ""
    image_links: str = ""
    description: str = ""
    loaded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("price")
    @classmethod
    def price_must_be_non_negative(cls, v):
        if v < 0:
            raise ValueError(f"price {v} cannot be negative")
        return v

    @field_validator("product_url", "title")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("field cannot be blank")
        return v


# ---------------------------------------------------------------------------
# 2. MongoDB connection (single cached client — cheap to reuse, expensive to recreate)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_client() -> MongoClient:
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    client.admin.command("ping")  # fail fast if Mongo isn't reachable
    logger.info("Connected to MongoDB at %s", MONGO_URI)
    return client


def get_collection(name: str):
    return get_client()[DB_NAME][name]


# ---------------------------------------------------------------------------
# 3. Row-to-record conversion (CSV gives you strings for everything — cast types here)
# ---------------------------------------------------------------------------
def _row_to_record(row: dict) -> ProductRecord:
    return ProductRecord(
        product_url=row.get("ProductUrl", "").strip(),
        title=row.get("Title", "").strip(),
        handle=row.get("Handle", "").strip(),
        color=row.get("Color", "").strip(),
        sku=row.get("SKU", "").strip(),
        category=row.get("Category", "").strip(),
        vendor=row.get("Vendor", "").strip(),
        availability=row.get("Availability", "False").strip().lower() == "true",
        price=float(row["Price"]) if row.get("Price", "").strip() else 0.0,
        size=row.get("Size", "").strip(),
        image_url=row.get("ImageUrl", "").strip(),
        image_links=row.get("ImageLinks", "").strip(),
        description=row.get("Description", "").strip(),
    )


# ---------------------------------------------------------------------------
# 4. Main loader: read CSV -> validate -> upsert into MongoDB
# ---------------------------------------------------------------------------
def load_csv_to_mongo(csv_path: str = CSV_PATH) -> dict:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Can't find {csv_path} — run step1_urls.py and step2_scrapper.py first."
        )

    valid_records, invalid_rows = [], []

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                valid_records.append(_row_to_record(row))
            except (ValidationError, ValueError) as e:
                invalid_rows.append({"row": row, "error": str(e)})

    logger.info("Read %d rows: %d valid, %d invalid",
                len(valid_records) + len(invalid_rows), len(valid_records), len(invalid_rows))

    # Quarantine bad rows instead of silently dropping them — lets you go back and see
    # exactly which products failed and why, instead of just noticing "some are missing".
    if invalid_rows:
        get_collection(QUARANTINE_COLLECTION).insert_many(invalid_rows, ordered=False)
        logger.warning("Quarantined %d invalid rows into '%s'", len(invalid_rows), QUARANTINE_COLLECTION)

    if not valid_records:
        return {"upserted_or_updated": 0, "quarantined": len(invalid_rows)}

    # Upsert on product_url — re-running this script (e.g. after a re-scrape) updates
    # existing products instead of creating duplicates.
    ops = [
        UpdateOne(
            {"product_url": rec.product_url},
            {"$set": rec.model_dump()},
            upsert=True,
        )
        for rec in valid_records
    ]

    result = get_collection(RAW_COLLECTION).bulk_write(ops, ordered=False)
    n_touched = result.upserted_count + result.modified_count
    logger.info("Upserted %d products (%d new, %d updated) into '%s'",
                n_touched, result.upserted_count, result.modified_count, RAW_COLLECTION)

    return {"upserted_or_updated": n_touched, "quarantined": len(invalid_rows)}


if __name__ == "__main__":
    load_csv_to_mongo()
