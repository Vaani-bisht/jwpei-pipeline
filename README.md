# JW PEI Product Data → AI Insight Pipeline

**Live demo:** https://jwpei-pipeline-intelligence.streamlit.app

## What this does
1. `scraper/step1_urls.py` — crawls JW PEI's bags collection, saves all product URLs to `data/bags_product_urls.csv`
2. `scraper/step2_scrapper.py` — hits JW PEI's Shopify GraphQL API for each URL, saves full product data to `data/bags_scraped_data.csv`
3. `database/mongo_loader.py` — validates and loads that CSV into MongoDB (`raw_products` collection)
4. `pipeline/clean_data.py` — cleans the raw data (parses sizes, fills missing fields, dedups) into `processed_products`
5. `ml/cluster_products.py` — groups products into clusters by description + price using TF-IDF + KMeans

## How to run it, in order

```bash
# one-time setup
pip install pymongo python-dotenv pandas numpy scikit-learn pydantic playwright curl_cffi beautifulsoup4 --break-system-packages
playwright install chromium
cp .env.example .env      # then edit MONGO_URI if you're using Atlas instead of local

# make sure MongoDB is running locally, e.g.:
docker run -d -p 27017:27017 --name mongo mongo

# run the full pipeline
cd scraper
python step1_urls.py
python step2_scrapper.py
cd ..

python database/mongo_loader.py
python pipeline/clean_data.py
python ml/cluster_products.py
```
