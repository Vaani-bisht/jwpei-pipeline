"""
Streamlit dashboard — the "face" of your pipeline. Reads directly from MongoDB
(processed_products + cluster_summaries), no recomputation needed.

Run from the project root:
    streamlit run dashboard/app.py
"""
import os

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()

st.set_page_config(page_title="JW PEI Product Intelligence", page_icon="👜", layout="wide")


def show_image(url: str):
    """
    Streamlit renamed st.image's width parameter between versions
    (use_column_width -> use_container_width), and different environments here may run
    different Streamlit versions (local venv vs. the pinned version on Streamlit Cloud).
    Try the current name first, fall back to the old one, so this works either way
    without needing to keep every environment in lockstep.
    """
    try:
        st.image(url, use_container_width=True)
    except TypeError:
        st.image(url, use_column_width=True)


def get_config(key: str, default: str) -> str:
    """Reads from Streamlit Cloud secrets if available, else falls back to local .env.
    st.secrets raises an error (not just a missing key) if no secrets.toml exists at all,
    which is the normal case when running locally — so we guard with try/except rather
    than relying on .get()'s default, which doesn't protect against that."""
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.getenv(key, default)


MONGO_URI = get_config("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = get_config("MONGO_DB_NAME", "jwpei_pipeline")


# ---------------------------------------------------------------------------
# Data loading — cached so we don't hit MongoDB on every single interaction
# ---------------------------------------------------------------------------
@st.cache_data(ttl=300)
def load_products() -> pd.DataFrame:
    client = MongoClient(MONGO_URI)
    df = pd.DataFrame(list(client[DB_NAME]["processed_products"].find({})))
    return df.drop(columns=["_id"], errors="ignore")


@st.cache_data(ttl=300)
def load_cluster_summaries() -> pd.DataFrame:
    client = MongoClient(MONGO_URI)
    df = pd.DataFrame(list(client[DB_NAME]["cluster_summaries"].find({})))
    if df.empty or "cluster" not in df.columns:
        return pd.DataFrame(columns=["cluster", "product_count", "avg_price", "min_price", "max_price", "top_terms", "top_colors"])
    return df.drop(columns=["_id"], errors="ignore").sort_values("cluster")


products_df = load_products()
summaries_df = load_cluster_summaries()

if products_df.empty:
    st.error("No data found in MongoDB. Run the pipeline first: mongo_loader.py → clean_data.py → cluster_products.py")
    st.stop()

CLUSTER_LABELS = {
    row["cluster"]: f"Cluster {row['cluster']} — {', '.join(row['top_terms'][:3])}"
    for _, row in summaries_df.iterrows()
} if not summaries_df.empty else {}


# ---------------------------------------------------------------------------
# Header + top-line KPIs
# ---------------------------------------------------------------------------
st.title("👜 JW PEI Product Intelligence Dashboard")
st.caption("End-to-end pipeline: Playwright scraping → MongoDB → cleaning → sentence embeddings + Gaussian Mixture clustering")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Products", f"{len(products_df):,}")
col2.metric("Avg Price", f"${products_df['price'].mean():.2f}")
col3.metric("Price Range", f"${products_df['price'].min():.0f} – ${products_df['price'].max():.0f}")
col4.metric("Clusters Found", f"{products_df['cluster'].nunique() if 'cluster' in products_df else 0}")

st.divider()


# ---------------------------------------------------------------------------
# Section 1: Cluster overview
# ---------------------------------------------------------------------------
st.header("Product Clusters")
st.caption("Products grouped using sentence embeddings + Gaussian Mixture clustering (k=9), selected via systematic evaluation — see /reports for benchmarks")

if not summaries_df.empty:
    left, right = st.columns([1, 1])

    with left:
        fig_count = px.bar(
            summaries_df, x="cluster", y="product_count",
            labels={"cluster": "Cluster", "product_count": "Number of Products"},
            title="Products per Cluster",
            color="cluster", color_continuous_scale="Blues",
        )
        fig_count.update_layout(showlegend=False)
        st.plotly_chart(fig_count, use_container_width=True)

    with right:
        fig_price = px.bar(
            summaries_df, x="cluster", y="avg_price",
            labels={"cluster": "Cluster", "avg_price": "Average Price ($)"},
            title="Average Price per Cluster",
            color="cluster", color_continuous_scale="Greens",
        )
        fig_price.update_layout(showlegend=False)
        st.plotly_chart(fig_price, use_container_width=True)

    # Cluster detail cards
    st.subheader("What's in each cluster?")
    cols = st.columns(len(summaries_df))
    for i, (_, row) in enumerate(summaries_df.iterrows()):
        with cols[i]:
            st.markdown(f"**Cluster {row['cluster']}**")
            st.markdown(f"{row['product_count']} products")
            st.markdown(f"Avg: ${row['avg_price']:.0f}")
            st.markdown(f"_{', '.join(row['top_terms'][:5])}_")
else:
    st.info("No cluster summaries found yet — run `python ml/cluster_products.py` to generate them.")

st.divider()


# ---------------------------------------------------------------------------
# Section 2: Price distribution (overall + by cluster)
# ---------------------------------------------------------------------------
st.header("Price Distribution")

price_view = st.radio("View by:", ["Overall", "By Cluster", "By Category"], horizontal=True)

if price_view == "Overall":
    fig = px.histogram(products_df, x="price", nbins=40, title="Price Distribution — All Products")
    st.plotly_chart(fig, use_container_width=True)

elif price_view == "By Cluster":
    if "cluster" not in products_df.columns:
        st.warning("No cluster data yet — run `python ml/cluster_products.py` first.")
    else:
        plot_df = products_df.copy()
        plot_df["cluster_label"] = plot_df["cluster"].map(CLUSTER_LABELS).fillna(plot_df["cluster"].astype(str))
        fig = px.box(
            plot_df, x="cluster_label", y="price",
            title="Price Spread per Cluster (box plot shows median, quartiles, outliers)",
            labels={"cluster_label": "Cluster", "price": "Price ($)"},
        )
        st.plotly_chart(fig, use_container_width=True)

elif price_view == "By Category":
    if "category" not in products_df.columns:
        st.warning("No category data found in processed_products.")
    else:
        fig = px.box(
            products_df, x="category", y="price",
            title="Price Spread per Category",
            labels={"category": "Category", "price": "Price ($)"},
        )
        st.plotly_chart(fig, use_container_width=True)

st.divider()


# ---------------------------------------------------------------------------
# Section 3: Color breakdown
# ---------------------------------------------------------------------------
st.header("Color Popularity")
if "color" in products_df.columns:
    color_counts = products_df["color"].value_counts().head(15).reset_index()
    color_counts.columns = ["color", "count"]
    fig = px.bar(
        color_counts, x="count", y="color", orientation="h",
        title="Top 15 Colors by Product Count",
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

st.divider()


# ---------------------------------------------------------------------------
# Section 4: Product explorer — browse/filter/search actual products
# ---------------------------------------------------------------------------
st.header("Product Explorer")

filter_col1, filter_col2, filter_col3 = st.columns(3)

with filter_col1:
    cluster_options = ["All"] + sorted(products_df["cluster"].unique().tolist()) if "cluster" in products_df else ["All"]
    selected_cluster = st.selectbox("Filter by cluster", cluster_options)

with filter_col2:
    price_min, price_max = float(products_df["price"].min()), float(products_df["price"].max())
    selected_price = st.slider("Price range", price_min, price_max, (price_min, price_max))

with filter_col3:
    search_term = st.text_input("Search title or description")

filtered_df = products_df.copy()
if selected_cluster != "All":
    filtered_df = filtered_df[filtered_df["cluster"] == selected_cluster]
filtered_df = filtered_df[
    (filtered_df["price"] >= selected_price[0]) & (filtered_df["price"] <= selected_price[1])
]
if search_term:
    mask = (
        filtered_df["title"].str.contains(search_term, case=False, na=False)
        | filtered_df["description"].str.contains(search_term, case=False, na=False)
    )
    filtered_df = filtered_df[mask]

st.caption(f"Showing {len(filtered_df)} of {len(products_df)} products")

display_cols = ["title", "color", "category", "price", "cluster", "availability"]
display_cols = [c for c in display_cols if c in filtered_df.columns]
st.dataframe(
    filtered_df[display_cols].sort_values("price", ascending=False),
    use_container_width=True,
    hide_index=True,
    height=400,
)

# Show product images for a small preview grid of the filtered results
st.subheader("Preview")
preview_df = filtered_df.head(8)
if not preview_df.empty and "image_url" in preview_df.columns:
    img_cols = st.columns(4)
    for i, (_, row) in enumerate(preview_df.iterrows()):
        with img_cols[i % 4]:
            if row.get("image_url"):
                show_image(row["image_url"])
            st.caption(f"{row['title'][:40]}\n${row['price']:.0f}")