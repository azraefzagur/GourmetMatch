from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px

from src.recommender import GourmetRecommender


BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="GourmetMatch",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource
def load_engine():
    return GourmetRecommender()


engine = load_engine()


# Custom styling
st.markdown("""
<style>
.block-container {
    max-width: 1400px;
    padding-top: 2rem;
}

.hero {
    background: linear-gradient(
        120deg, #123e33, #28664e
    );
    padding: 38px;
    border-radius: 20px;
    color: white;
    margin-bottom: 24px;
}

.hero h1 {
    color: white;
    font-size: 42px;
    margin: 0;
}

.hero p {
    color: #dce9df;
    font-size: 17px;
    margin-top: 10px;
}

[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #dce5db;
    border-radius: 14px;
    padding: 20px;
}

.stButton > button {
    border-radius: 10px;
    min-height: 45px;
}
</style>
""", unsafe_allow_html=True)


# Sidebar
st.sidebar.title("🍃 GourmetMatch")

st.sidebar.caption(
    "Intelligent Food Discovery"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Recommendations",
        "User Profile",
        "Model Analytics",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Amazon Reviews 2023"
)

st.sidebar.caption(
    "Grocery & Gourmet Food"
)


# Helper functions
def get_image_url(images):

    if isinstance(images, list):

        for image in images:

            if isinstance(image, dict):

                for key in ["large", "hi_res", "thumb"]:

                    url = image.get(key)

                    if (
                        isinstance(url, str)
                        and url.startswith("https://")
                    ):
                        return url

    return None


def format_category(categories):

    if isinstance(categories, list) and categories:
        return " / ".join(categories[-2:])

    return "Grocery & Gourmet Food"


def show_product(product, rank=None):

    with st.container(border=True):

        if rank is not None:
            st.caption(f"RECOMMENDATION #{rank}")

        image_url = get_image_url(
            product.get("images")
        )

        image_col, details_col = st.columns(
            [1, 2]
        )

        with image_col:

            if image_url:
                st.image(image_url)
            else:
                st.markdown("### 📦")
                st.caption("No image available")

        with details_col:

            st.subheader(
                str(product["title"])
            )

            st.caption(
                format_category(
                    product.get("categories")
                )
            )

            store = product.get("store")

            if pd.notna(store) and store:
                st.write(f"Store: {store}")

            price = product.get("price")

            if pd.notna(price):
                st.markdown(f"**${float(price):.2f}**")
                st.caption("Historical dataset price")
            else:
                st.caption("Price unavailable")

        if "recommendation_score" in product:

            score = float(
                product["recommendation_score"]
            )

            st.progress(
                min(1.0, max(0.0, score)),
                text=f"Recommendation score: {score:.4f}"
            )

            c1, c2 = st.columns(2)

            c1.caption(
                f"Content similarity: "
                f"{product['content_similarity']:.4f}"
            )

            c2.caption(
                f"Popularity score: "
                f"{product['popularity_score']:.4f}"
            )

        with st.expander("Product details"):

            description = product.get("description")

            if isinstance(description, list) and description:

                st.write(" ".join(description))

            else:

                st.caption("No description available")

            st.caption(
                f"Product ID: {product['parent_asin']}"
            )


users = engine.get_users()

default_user = "AF2BLE54TEMGZ546U763ZHZRXC4A"

default_index = (
    users.index(default_user)
    if default_user in users else 0
)


# Recommendations page
if page == "Recommendations":

    st.markdown("""
    <div class="hero">
        <h1>Discover your next favorite.</h1>
        <p>Personalized grocery recommendations
        powered by content-based intelligence.</p>
    </div>
    """, unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Product Catalog",
        f"{len(engine.products):,}"
    )

    m2.metric(
        "User Profiles",
        f"{len(users):,}"
    )

    m3.metric(
        "Raw Sample Reviews",
        "100,000"
    )

    st.subheader("Personalize your recommendations")

    col1, col2 = st.columns(2)

    with col1:

        user_id = st.selectbox(
            "Select User ID",
            users,
            index=default_index
        )

        manual_id = st.text_input(
            "Or enter a User ID manually",
            placeholder="Enter user ID"
        )

    with col2:

        method_name = st.selectbox(
            "Recommendation Method",
            [
                "Content-Based Filtering",
                "Enhanced Hybrid Model",
                "Popularity Baseline"
            ]
        )

        method_map = {
            "Content-Based Filtering": "content",
            "Enhanced Hybrid Model": "hybrid",
            "Popularity Baseline": "popularity"
        }

        st.caption(
            "Top 5 recommendations"
        )

    selected_user = manual_id.strip() or user_id

    if st.button(
        "Generate Recommendations",
        type="primary",
        use_container_width=True
    ):

        if selected_user not in engine.user_history:

            st.error(
                "Unknown User ID. Please enter "
                "a valid user ID."
            )

            st.session_state.pop(
                "recommendations", None
            )

        else:

            with st.spinner(
                "Finding products for you..."
            ):

                recommendations = engine.recommend(
                    selected_user,
                    method=method_map[method_name],
                    top_k=5
                )

                st.session_state["recommendations"] = (
                    recommendations
                )

                st.session_state["selected_method"] = (
                    method_name
                )

                st.session_state["selected_user"] = (
                    selected_user
                )

    if "recommendations" in st.session_state:

        recommendations = st.session_state[
            "recommendations"
        ]

        if recommendations.empty:

            st.warning(
                "No recommendations available."
            )

        else:

            st.divider()

            st.header("Recommended for you")

            st.caption(
                f"User: {st.session_state['selected_user']} "
                f"| Method: "
                f"{st.session_state['selected_method']}"
            )

            for rank, (_, product) in enumerate(
                recommendations.iterrows(),
                start=1
            ):

                show_product(product, rank)


# User profile page
elif page == "User Profile":

    st.title("User Preference Profile")

    st.write(
        "Explore historical positive interactions "
        "used to construct user preference profiles."
    )

    user_id = st.selectbox(
        "Select User ID",
        users,
        index=default_index
    )

    history = engine.get_user_history(user_id)

    st.metric(
        "Liked Training Products",
        len(history)
    )

    category_counts = (
        history["categories"]
        .apply(format_category)
        .value_counts()
        .head(10)
        .reset_index()
    )

    category_counts.columns = [
        "Category", "Products"
    ]

    fig = px.bar(
        category_counts,
        x="Products",
        y="Category",
        orientation="h",
        color_discrete_sequence=["#23634D"],
        title="Top User Interests"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Previously liked products")

    st.dataframe(
        history[
            ["title", "store", "price"]
        ],
        use_container_width=True,
        hide_index=True
    )


# Model analytics page
elif page == "Model Analytics":

    st.title("Model Performance Analytics")

    st.write(
        "Offline evaluation of recommendation models."
    )

    results = pd.read_csv(
        BASE_DIR / "results/final_test_results.csv"
    )

    best_model = results.loc[
        results["MAP@5"].idxmax()
    ]

    st.subheader("Best-performing model")

    st.success(best_model["Model"])

    metrics = st.columns(4)

    for col, metric in zip(
        metrics,
        [
            "Precision@5",
            "Recall@5",
            "MAP@5",
            "Hit Rate@5"
        ]
    ):

        col.metric(
            metric,
            f"{best_model[metric] * 100:.2f}%"
        )

    metric_data = results.melt(
        id_vars=["Model"],
        value_vars=[
            "Precision@5",
            "Recall@5",
            "MAP@5",
            "Hit Rate@5"
        ],
        var_name="Metric",
        value_name="Score"
    )

    fig = px.bar(
        metric_data,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        color_discrete_sequence=[
            "#94A3B8",
            "#D97706",
            "#23634D"
        ],
        title="Final Test Comparison"
    )

    fig.update_yaxes(tickformat=".1%")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Final evaluation results")

    st.dataframe(
        results.round(6),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Validation experiments")

    validation = pd.read_csv(
        BASE_DIR / "results/validation_results.csv"
    )

    st.dataframe(
        validation.round(6),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Evaluation scores measure exact held-out "
        "product matches, not purchase probabilities."
    )


# About page
elif page == "About Project":

    st.title("About GourmetMatch")

    st.markdown("""
    ### Project Overview

    GourmetMatch is a personalized content-based
    recommendation system developed using the
    Amazon Reviews 2023 dataset.

    ### Dataset

    - Category: Grocery and Gourmet Food
    - Raw sample: 100,000 reviews
    - Product catalog: 47,961 products
    - Eligible users: 3,122
    - Metadata coverage: 100% of sampled products

    ### Methodology

    1. Data collection and preprocessing
    2. Chronological train/test division
    3. TF-IDF feature extraction
    4. User preference profile construction
    5. Cosine similarity computation
    6. Top 5 recommendation generation
    7. Offline performance evaluation

    ### Recommendation Models

    **Content-Based Filtering**

    Uses the average TF-IDF vector of previously
    liked products to find similar items.

    **Enhanced Hybrid Model**

    Combines content similarity and normalized
    product popularity.

    """)

    st.latex(
        r"S(u,i)=0.6C(u,i)+0.4P(i)"
    )

    st.markdown("""
    ### Evaluation

    - Precision@5
    - Recall@5
    - Mean Average Precision (MAP@5)
    - Hit Rate@5

    ### Dataset Source

    [Amazon Reviews 2023](
    https://amazon-reviews-2023.github.io/)
    """)


st.divider()

st.caption(
    "GourmetMatch | Content-Based Recommendation "
    "System | Amazon Reviews 2023"
)