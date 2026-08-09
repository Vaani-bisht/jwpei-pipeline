"""
Quick sanity-check script — run this after cluster_products.py to see what you actually got.
    python check_results.py
"""
import os
import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()
client = MongoClient(os.getenv("MONGO_URI"))
db = client[os.getenv("MONGO_DB_NAME", "jwpei_pipeline")]

df = pd.DataFrame(list(db["processed_products"].find({})))

print(f"\nTotal products: {len(df)}")
print(f"\nProducts per cluster:")
print(df["cluster"].value_counts().sort_index())

print(f"\nAvg price per cluster:")
print(df.groupby("cluster")["price"].mean().round(2))

print(f"\nSample titles from each cluster:")
for c in sorted(df["cluster"].unique()):
    sample = df[df["cluster"] == c]["title"].head(3).tolist()
    print(f"  Cluster {c}: {sample}")