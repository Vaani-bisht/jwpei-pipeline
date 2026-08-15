"""
Quick lookup: prints the most recent saved evaluation summary (best config + stability
test result) from MongoDB — use this if you missed the terminal output from
ml/evaluate_clustering.py, since it saves this same info there too.
    python check_evaluation_summary.py
"""
import os
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()
client = MongoClient(os.getenv("MONGO_URI"))
db = client[os.getenv("MONGO_DB_NAME", "jwpei_pipeline")]

latest = db["evaluation_results"].find_one(sort=[("run_at", -1)])

if latest:
    print("\n=== Most recent evaluation run ===")
    print(f"Run at: {latest['run_at']}")
    print(f"Total experiments: {latest['n_experiments']}")
    print(f"\nBest config:\n{latest['best_config']}")
    print(f"\nStability test:\n{latest['stability']}")
else:
    print("No evaluation_results found — run ml/evaluate_clustering.py first.")