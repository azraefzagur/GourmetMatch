"""GourmetMatch presentation layer. Model and ranking logic live in src."""

from html import escape
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.recommender import GourmetRecommender


BASE_DIR = Path(__file__).resolve().parent
GREEN, LEAF, SAGE, CREAM = "#153F32", "#23634D", "#DCE8CE", "#F7F8F3"
METRICS = ["Precision@5", "Recall@5", "MAP@5", "Hit Rate@5"]
METHODS = {
    "Content-Based": "content",
    "Hybrid · 60% content / 40% popularity": "hybrid",
    "Popularity": "popularity",
}

st.set_page_config(
    page_title="GourmetMatch | Food discovery",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_engine():
    return GourmetRecommender()


@st.cache_data
def load_results(filename):
    return pd.read_csv(BASE_DIR / "results" / filename)


st.markdown(
    """
<style>
  .stApp { background: #F7F8F3; color: #153F32; }
  .block-container { max-width: 1420px; padding-top: 1.6rem; padding-bottom: 2rem; }
  h1, h2, h3 { color: #153F32; letter-spacing: -.035em; }
  h1 { font-size: clamp(2rem, 3vw, 2.8rem); }
  h2 { font-size: clamp(1.35rem, 2vw, 1.8rem); }
  [data-testid="stSidebar"] { background: #153F32; }
  [data-testid="stSidebar"] * { color: #FFFFFF; }
  [data-testid="stSidebar"] [role="radiogroup"] label {
    padding: .55rem .7rem; border-radius: .7rem; margin: .12rem 0;
  }
  [data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: rgba(220, 232, 206, .12);
  }
  .brand { padding: .65rem .3rem 1.3rem; }
  .brand-mark { display:inline-flex; align-items:center; justify-content:center;
    width: 2.3rem; height: 2.3rem; border-radius: .75rem; background: #DCE8CE;
    color: #153F32; font-size: 1.25rem; margin-right: .55rem; }
  .brand-name { font-size: 1.35rem; font-weight: 750; color: #FFFFFF; letter-spacing: -.04em; }
  .brand-caption { margin: .45rem 0 0; color: #DCE8CE; font-size: .84rem; }
  .eyebrow { font-size: .76rem; font-weight: 750; letter-spacing: .14em;
    text-transform: uppercase; color: #23634D; margin: 0 0 .55rem; }
  .hero { background: linear-gradient(120deg, #153F32 0%, #23634D 100%);
    border-radius: 1.25rem; padding: 2rem 2.25rem; color: #FFFFFF;
    box-shadow: 0 12px 32px rgba(21,63,50,.10); margin-bottom: 1.3rem; }
  .hero .eyebrow { color: #DCE8CE; }
  .hero h1 { color: #FFFFFF; margin: 0 0 .5rem; line-height: 1.08; }
  .hero p:last-child { color: #E9F0E4; margin: 0; max-width: 46rem; }
  .section-intro { color: #50685D; margin: -.25rem 0 1rem; }
  .product-media { height: 190px; border-radius: .85rem; background: #FFFFFF;
    border: 1px solid #E4EBE0; display:flex; align-items:center;
    justify-content:center; overflow:hidden; margin-bottom: .9rem; }
  .product-media img { width:100%; height:100%; object-fit:contain; padding: .75rem; }
  .image-fallback { text-align:center; color: #50685D; font-size: .85rem; }
  .image-fallback span { display:block; font-size: 2rem; margin-bottom: .25rem; }
  .product-rank { color:#23634D; font-size:.72rem; font-weight:750;
    letter-spacing:.11em; text-transform:uppercase; margin-bottom:.45rem; }
  .product-title { color:#153F32; font-size:1.05rem; font-weight:700;
    line-height:1.38; min-height:2.9em; display:-webkit-box;
    -webkit-box-orient:vertical; -webkit-line-clamp:2; overflow:hidden; }
  .product-category { color:#50685D; font-size:.8rem; line-height:1.35;
    margin:.45rem 0 .8rem; min-height:2.7em; display:-webkit-box;
    -webkit-box-orient:vertical; -webkit-line-clamp:2; overflow:hidden; }
  .product-meta { border-top:1px solid #E4EBE0; padding-top:.7rem;
    display:grid; grid-template-columns: 1fr 1fr; gap:.65rem; }
  .product-meta small, .score-line small { display:block; color:#64776C; font-size:.7rem; }
  .product-meta strong, .score-line strong { display:block; color:#153F32;
    font-size:.9rem; overflow-wrap:anywhere; }
  .score-line { display:flex; align-items:center; justify-content:space-between;
    gap:.5rem; padding:.75rem 0 .15rem; }
  .score-line strong { color:#23634D; }
  [class*="st-key-product_card_"] [data-testid="stVerticalBlockBorderWrapper"] {
    background:#FFFFFF; border:1px solid #E1E9DD; border-radius:1rem;
    box-shadow:0 6px 22px rgba(21,63,50,.045);
  }
  [data-testid="stMetric"] { background:#FFFFFF; border:1px solid #E1E9DD;
    border-radius:1rem; padding:1rem 1.15rem;
    box-shadow:0 4px 16px rgba(21,63,50,.035); }
  [data-testid="stMetricLabel"] { color:#50685D; }
  .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
    background:#23634D; color:#FFFFFF; border-radius:.7rem; min-height:2.8rem;
  }
  .stButton > button, .stFormSubmitButton > button { border-radius:.7rem; }
  .stPlotlyChart, [data-testid="stDataFrame"] { background:#FFFFFF;
    border:1px solid #E1E9DD; border-radius:1rem; overflow:hidden; }
  @media (max-width: 640px) {
    .block-container { padding: 1rem .85rem 2rem; }
    .hero { padding:1.4rem; }
    .product-media { height:160px; }
  }
</style>
""",
    unsafe_allow_html=True,
)


def safe_text(value, fallback="Unavailable"):
    if value is None or isinstance(value, float) and pd.isna(value):
        return fallback
    text = str(value).strip()
    return text if text and text.lower() != "nan" else fallback


def get_image_url(images):
    if isinstance(images, list):
        for image in images:
            if isinstance(image, dict):
                for key in ("large", "hi_res", "thumb"):
                    url = image.get(key)
                    if isinstance(url, str) and url.startswith("https://"):
                        return url
    return None


def category_text(categories):
    if isinstance(categories, list):
        parts = [str(part).strip() for part in categories if str(part).strip()]
        if parts:
            return " / ".join(parts)
    return "Category unavailable"


def price_text(price):
    try:
        if pd.notna(price):
            return f"${float(price):,.2f}"
    except (TypeError, ValueError):
        pass
    return "Unavailable"


def explanation(product, method):
    content = float(product["content_similarity"])
    popularity = float(product["popularity_score"])
    if method == "content":
        return f"Ranked by content similarity ({content:.4f}) to this user's liked products."
    if method == "popularity":
        return f"Ranked by the product's normalized popularity score ({popularity:.4f})."
    return (
        f"Ranked using 60% content similarity ({content:.4f}) and "
        f"40% normalized popularity ({popularity:.4f})."
    )


def product_card(product, rank, method):
    title = safe_text(product.get("title"), "Untitled product")
    category = category_text(product.get("categories"))
    store = safe_text(product.get("store"), "Store unavailable")
    price = price_text(product.get("price"))
    image_url = get_image_url(product.get("images"))
    image_markup = (
        f'<img src="{escape(image_url, quote=True)}" alt="{escape(title, quote=True)}" loading="lazy">'
        if image_url else '<div class="image-fallback"><span>◌</span>Image unavailable</div>'
    )
    score = float(product["recommendation_score"])
    with st.container(border=True, key=f"product_card_{rank}"):
        st.markdown(
            f"""<div class="product-media">{image_markup}</div>
<div class="product-rank">Discovery {rank:02d}</div>
<div class="product-title" title="{escape(title, quote=True)}">{escape(title)}</div>
<div class="product-category">{escape(category)}</div>
<div class="product-meta"><div><small>Historical price</small><strong>{escape(price)}</strong></div>
<div><small>Store</small><strong>{escape(store)}</strong></div></div>
<div class="score-line"><small>Recommendation score</small><strong>{score:.4f}</strong></div>""",
            unsafe_allow_html=True,
        )
        with st.popover("View product details", width="stretch"):
            st.subheader(title)
            st.caption(category)
            st.write(f"**Store:** {store}")
            st.write(f"**Historical price:** {price}")
            st.write(f"**Recommendation score:** {score:.4f}")
            st.write(explanation(product, method))
            st.caption(
                f"Content similarity: {float(product['content_similarity']):.4f} · "
                f"Popularity score: {float(product['popularity_score']):.4f}"
            )
            description = product.get("description")
            st.markdown("**Description**")
            st.write(
                " ".join(map(str, description))
                if isinstance(description, list) and description else "No description available."
            )
            st.caption(f"Product ID: {safe_text(product.get('parent_asin'))}")


def page_header(label, title, description):
    st.markdown(f'<p class="eyebrow">{escape(label)}</p>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="section-intro">{escape(description)}</p>', unsafe_allow_html=True)


def style_chart(fig, height=390):
    fig.update_layout(
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color=GREEN, family="sans-serif", size=12),
        margin=dict(l=20, r=25, t=35, b=30),
        legend_title_text="",
        hoverlabel=dict(bgcolor="#FFFFFF", font_color=GREEN),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E8EEE4", zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig


engine = load_engine()
users = engine.get_users()
default_user = "AF2BLE54TEMGZ546U763ZHZRXC4A"
default_index = users.index(default_user) if default_user in users else 0

with st.sidebar:
    st.markdown(
        '<div class="brand"><span class="brand-mark">✦</span>'
        '<span class="brand-name">GourmetMatch</span>'
        '<p class="brand-caption">A more considered way to discover food.</p></div>',
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Explore",
        ["Recommendations", "User Profile", "Model Analytics", "About Project"],
    )
    st.divider()
    st.caption("DATASET")
    st.write("Amazon Reviews 2023")
    st.caption("Grocery & Gourmet Food")


if page == "Recommendations":
    st.markdown(
        '<section class="hero"><p class="eyebrow">PERSONALIZED FOOD DISCOVERY</p>'
        '<h1>Find something worth trying.</h1>'
        '<p>Explore five ranked grocery picks shaped by real product content and historical interactions.</p>'
        '</section>',
        unsafe_allow_html=True,
    )
    a, b, c = st.columns(3)
    a.metric("Products in catalog", f"{len(engine.products):,}")
    b.metric("Available user profiles", f"{len(users):,}")
    c.metric("Recommendations per search", "5")

    st.subheader("Make it yours")
    st.markdown('<p class="section-intro">Choose a known profile and a ranking method.</p>', unsafe_allow_html=True)
    with st.form("recommendation_form"):
        left, right = st.columns(2)
        with left:
            chosen_user = st.selectbox("User ID", users, index=default_index)
            manual_id = st.text_input("Or enter a User ID", placeholder="Enter an existing User ID")
        with right:
            method_label = st.selectbox(
    "Ranking method",
    list(METHODS),
    index=1,
    filter_mode=None,
    accept_new_options=False
)
            st.caption("Scores are ranking values, not purchase probabilities.")
        submitted = st.form_submit_button("Find my five picks", type="primary", width="stretch")

    if submitted:
        selected_user = manual_id.strip() or chosen_user
        if selected_user not in engine.user_history:
            st.session_state.pop("recommendation_result", None)
            st.error("Unknown User ID. Select an available profile or enter a valid User ID.")
        else:
            with st.spinner("Finding your recommendations…"):
                try:
                    result = engine.recommend(selected_user, method=METHODS[method_label], top_k=5)
                except Exception as exc:
                    st.session_state.pop("recommendation_result", None)
                    st.error(f"Recommendations could not be loaded: {exc}")
                else:
                    st.session_state["recommendation_result"] = (result, selected_user, method_label)

    if "recommendation_result" in st.session_state:
        recommendations, selected_user, method_label = st.session_state["recommendation_result"]
        st.divider()
        st.subheader("Selected for this profile")
        st.markdown(
            f'<p class="section-intro">{escape(method_label)} · User {escape(selected_user)} · '
            f'{len(recommendations)} products</p>', unsafe_allow_html=True,
        )
        if recommendations.empty:
            st.info("No eligible products were found for this profile. Try another User ID.")
        else:
            for start in range(0, len(recommendations), 3):
                columns = st.columns(3, gap="medium")
                for offset, (_, product) in enumerate(recommendations.iloc[start:start + 3].iterrows()):
                    with columns[offset]:
                        product_card(product, start + offset + 1, METHODS[method_label])
    else:
        st.info("Choose a profile and select **Find my five picks** to see recommendations.")


elif page == "User Profile":
    page_header(
        "YOUR TASTE, IN CONTEXT", "User preference profile",
        "Explore the liked training products that shape a user's content profile.",
    )
    user_id = st.selectbox("User ID", users, index=default_index, key="profile_user")
    history = engine.get_user_history(user_id)
    st.metric("Liked products in training history", f"{len(history):,}")
    if history.empty:
        st.info("No liked products are available for this profile.")
    else:
        category_counts = history["categories"].apply(category_text).value_counts().head(10)
        chart_data = category_counts.rename_axis("Category").reset_index(name="Products")
        chart_data = chart_data.sort_values("Products", ascending=True)
        st.subheader("Top interests")
        st.caption("Counts of liked products by their recorded category path.")
        fig = px.bar(
            chart_data, x="Products", y="Category", orientation="h",
            color_discrete_sequence=[LEAF], text="Products",
        )
        fig.update_traces(textposition="outside", cliponaxis=False, hovertemplate="%{y}<br>%{x} liked products<extra></extra>")
        fig.update_layout(showlegend=False, yaxis_title=None, xaxis_title="Liked products")
        st.plotly_chart(style_chart(fig, max(330, 44 * len(chart_data))), width="stretch")
        st.subheader("Previously liked products")
        display = history[["title", "store", "price"]].copy()
        display["store"] = display["store"].apply(lambda value: safe_text(value, "Unavailable"))
        st.dataframe(
            display, width="stretch", hide_index=True,
            column_config={
                "title": st.column_config.TextColumn("Product", width="large"),
                "store": "Store",
                "price": st.column_config.NumberColumn("Historical price (USD)", format="$%.2f"),
            },
        )


elif page == "Model Analytics":
    page_header(
        "MEASURED ON HELD-OUT DATA", "Model analytics",
        "Compare the recorded offline results. These metrics describe exact held-out product matches.",
    )
    results = load_results("final_test_results.csv")
    validation = load_results("validation_results.csv")
    best = results.loc[results["MAP@5"].idxmax()]
    st.markdown("**Highest MAP@5 on the final test**")
    st.success(f"{best['Model']} · evaluated on {int(best['Users']):,} users")
    cols = st.columns(4)
    for col, metric in zip(cols, METRICS):
        col.metric(metric, f"{best[metric]:.2%}")

    st.subheader("Final test comparison")
    metric = st.selectbox(
    "Compare metric",
    METRICS,
    index=2,
    filter_mode=None,
    accept_new_options=False
)
    fig = px.bar(
        results.sort_values(metric, ascending=True),
        x=metric, y="Model", orientation="h", color="Model",
        color_discrete_sequence=[SAGE, LEAF, GREEN], text=metric,
    )
    fig.update_traces(texttemplate="%{x:.2%}", textposition="outside", cliponaxis=False)
    fig.update_layout(showlegend=False, yaxis_title=None, xaxis_title=metric)
    fig.update_xaxes(tickformat=".0%", range=[0, float(results[metric].max()) * 1.22])
    st.plotly_chart(style_chart(fig, 310), width="stretch")

    with st.expander("View all final test metrics", expanded=True):
        st.dataframe(results, width="stretch", hide_index=True)
    with st.expander("View validation experiments"):
        st.dataframe(validation, width="stretch", hide_index=True)
    st.caption("Evaluation metrics and recommendation scores are not purchase probabilities.")


elif page == "About Project":
    page_header(
        "THE PROJECT", "About GourmetMatch",
        "A food discovery interface built on the Amazon Reviews 2023 Grocery & Gourmet Food data.",
    )
    a, b = st.columns([1.25, 1], gap="large")
    with a:
        st.subheader("How it works")
        st.write(
            "GourmetMatch builds each user profile from liked training products. "
            "TF-IDF features describe product content, and cosine similarity compares "
            "unseen products with that profile. Previously seen and invalid-vector products "
            "are excluded from the ranked results."
        )
        st.subheader("Three ways to rank")
        st.markdown(
            "**Content-Based:** cosine similarity to the user's liked products.\n\n"
            "**Hybrid:** 60% content similarity and 40% normalized popularity.\n\n"
            "**Popularity:** normalized product popularity alone."
        )
        st.caption("The hybrid weight is read from the existing model artifacts (α = 0.6).")
    with b:
        st.subheader("What the data contains")
        st.metric("Products in catalog", f"{len(engine.products):,}")
        st.metric("Eligible user profiles", f"{len(users):,}")
        st.write(
            "Product titles, categories, store names, historical prices and images "
            "come from the stored product metadata. Some fields may be unavailable."
        )
    st.divider()
    st.subheader("Evaluation and source")
    st.write(
        "Recorded validation and final test results are available on the Model Analytics page. "
        "Precision@5, Recall@5, MAP@5 and Hit Rate@5 measure held-out matches."
    )
    st.markdown("Dataset: [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/)")

st.divider()
st.caption("GourmetMatch · Amazon Reviews 2023 · Historical catalog information")
