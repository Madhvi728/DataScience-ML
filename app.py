import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")

PRIMARY = "#4F46E5"
ACCENT = "#F59E0B"
TEAL = "#14B8A6"

st.markdown(
    f"""
    <style>
    .hero {{
        background: linear-gradient(120deg, {PRIMARY} 0%, #7C3AED 55%, #EC4899 100%);
        padding: 28px 32px; border-radius: 18px; color: white; margin-bottom: 18px;
    }}
    .hero h1 {{ margin: 0; font-size: 2.1rem; }}
    .hero p {{ margin: 6px 0 0 0; opacity: 0.92; }}
    .price-card {{
        background: linear-gradient(135deg, #ECFDF5, #D1FAE5);
        border: 1px solid #A7F3D0; border-radius: 18px; padding: 24px; text-align: center;
    }}
    .price-card h2 {{ color: #065F46; margin: 0; font-size: 2.6rem; }}
    .price-card span {{ color: #047857; font-size: 0.95rem; }}
    .kpi {{
        background: white; border: 1px solid #E5E7EB; border-radius: 14px;
        padding: 14px 16px; box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }}
    .kpi small {{ color: #6B7280; }}
    .kpi h3 {{ margin: 2px 0 0 0; color: #111827; }}
    </style>
    """,
    unsafe_allow_html=True,)


from pathlib import Path

BASE = Path(__file__).parent  # look next to app.py, not the terminal's folder


@st.cache_resource
def load_bundle():
    for name in ("model.pkl", "model.joblib"):
        p = BASE / name
        if p.exists():
            return joblib.load(p)
    return None


bundle = load_bundle()
if bundle is None:
    st.error(f"model.pkl not found in: {BASE}. Save it from your notebook into this folder.")
    st.stop()
if not isinstance(bundle, dict):
    st.error("The saved file contains only the model. Save the full bundle (see the save cell) "
             "instead of joblib.dump(rf, ...).")
    st.stop()
model = bundle["model"]
options = bundle["options"]
defaults = bundle["defaults"]
data = bundle.get("data")
test_results = bundle.get("test_results")
metrics = bundle.get("metrics", {})
importance = bundle.get("importance")

st.markdown(
    """
    <div class="hero">
        <h1>🏠 House Price Predictor</h1>
        <p>Enter the property details in the sidebar, then explore the market and model in the tabs below.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------- Sidebar inputs ----------------
with st.sidebar:
    st.header("🔧 Property details")
    area = st.number_input("Area (sqft)", 100.0, 30000.0, float(defaults["area"]), 50.0)
    c1, c2 = st.columns(2)
    bedRoom = c1.number_input("Bedrooms", 1, 15, int(defaults["bedRoom"]))
    bathroom = c2.number_input("Bathrooms", 1, 15, int(defaults["bathroom"]))
    c3, c4 = st.columns(2)
    balcony = c3.selectbox("Balconies (4 = 3+)", [0, 1, 2, 3, 4], index=1)
    floorNum = c4.number_input("Floor", 0, 50, int(defaults["floorNum"]))

    society = st.selectbox("Society / Locality", options["society"])
    facing = st.selectbox("Facing", options["facing"])
    agePossession = st.selectbox("Age / Possession", options["agePossession"])

    st.subheader("Amenities")
    furnishDetails_count = st.slider("Furnishing items", 0, 30, int(defaults["furnishDetails_count"]))
    features_count = st.slider("Features", 0, 50, int(defaults["features_count"]))
    nearbyLocations_count = st.slider("Nearby locations", 0, 50, int(defaults["nearbyLocations_count"]))

    st.subheader("Ratings")
    env_rating = st.slider("Environment", 0.0, 5.0, float(defaults["env_rating"]), 0.1)
    lifestyle_rating = st.slider("Lifestyle", 0.0, 5.0, float(defaults["lifestyle_rating"]), 0.1)
    safety_rating = st.slider("Safety", 0.0, 5.0, float(defaults["safety_rating"]), 0.1)

row = pd.DataFrame([{
    "area": area, "bedRoom": bedRoom, "bathroom": bathroom, "balcony": balcony,
    "floorNum": floorNum, "env_rating": env_rating, "lifestyle_rating": lifestyle_rating,
    "safety_rating": safety_rating, "furnishDetails_count": furnishDetails_count,
    "features_count": features_count, "nearbyLocations_count": nearbyLocations_count,
    "society": society, "facing": facing, "agePossession": agePossession,
}])
pred = float(model.predict(row)[0])
mae = metrics.get("mae")

tab1, tab2, tab3 = st.tabs(["💰 Prediction", "📊 Market insights", "🎯 Model performance"])

# ---------------- Tab 1: Prediction ----------------
with tab1:
    left, right = st.columns([1, 1.4])

    with left:
        range_txt = ""
        if mae:
            range_txt = f"Likely range: ₹ {max(pred - mae, 0):.2f} – {pred + mae:.2f} Cr (± typical error)"
        st.markdown(
            f"""<div class="price-card"><span>Estimated price</span>
            <h2>₹ {pred:.2f} Cr</h2><span>{range_txt}</span></div>""",
            unsafe_allow_html=True,
        )
        st.write("")
        k1, k2 = st.columns(2)
        k1.markdown(
            f'<div class="kpi"><small>Price per sqft</small><h3>₹ {pred * 1e7 / area:,.0f}</h3></div>',
            unsafe_allow_html=True,
        )
        if data is not None:
            similar = data[data["bedRoom"] == bedRoom]["price"]
            med = similar.median() if len(similar) else data["price"].median()
            k2.markdown(
                f'<div class="kpi"><small>Median for {bedRoom} BHK</small><h3>₹ {med:.2f} Cr</h3></div>',
                unsafe_allow_html=True,
            )

    with right:
        if data is not None:
            fig = px.histogram(data, x="price", nbins=40, color_discrete_sequence=[PRIMARY],
                               title="Where your estimate sits in the market")
            fig.add_vline(x=pred, line_width=3, line_dash="dash", line_color=ACCENT,
                          annotation_text="Your estimate", annotation_position="top")
            fig.update_layout(xaxis_title="Price (Cr)", yaxis_title="Listings",
                              height=330, margin=dict(t=50, b=10))
            st.plotly_chart(fig, use_container_width=True)

    if data is not None:
        fig = px.scatter(data, x="area", y="price", color="bedRoom", opacity=0.65,
                         color_continuous_scale="Viridis", title="Area vs price (all listings)")
        fig.add_trace(go.Scatter(x=[area], y=[pred], mode="markers", name="Your property",
                                 marker=dict(symbol="star", size=20, color=ACCENT,
                                             line=dict(width=1.5, color="black"))))
        fig.update_layout(xaxis_title="Area (sqft)", yaxis_title="Price (Cr)",
                          height=420, margin=dict(t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)

# ---------------- Tab 2: Market insights ----------------
with tab2:
    if data is None:
        st.info("Market data not found in model.pkl. Re-save the bundle with the 'data' key.")
    else:
        a, b = st.columns(2)

        by_soc = (data.groupby("society")["price"].agg(["mean", "count"])
                  .query("count >= 5").nlargest(10, "mean").reset_index())
        fig = px.bar(by_soc, x="mean", y="society", orientation="h", color="mean",
                     color_continuous_scale="Purples", title="Top 10 societies by average price")
        fig.update_layout(yaxis=dict(autorange="reversed"), xaxis_title="Avg price (Cr)",
                          yaxis_title="", coloraxis_showscale=False, height=400)
        a.plotly_chart(fig, use_container_width=True)

        fig = px.box(data, x="bedRoom", y="price", color_discrete_sequence=[TEAL],
                     title="Price by number of bedrooms")
        fig.update_layout(xaxis_title="Bedrooms", yaxis_title="Price (Cr)", height=400)
        b.plotly_chart(fig, use_container_width=True)

        c, d = st.columns(2)
        by_face = data.groupby("facing")["price"].median().sort_values(ascending=False).reset_index()
        fig = px.bar(by_face, x="facing", y="price", color="price",
                     color_continuous_scale="Tealgrn", title="Median price by facing")
        fig.update_layout(xaxis_title="", yaxis_title="Median price (Cr)",
                          coloraxis_showscale=False, height=380)
        c.plotly_chart(fig, use_container_width=True)

        num = data.select_dtypes("number")
        fig = px.imshow(num.corr().round(2), text_auto=True, aspect="auto",
                        color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        title="Correlation heatmap")
        fig.update_layout(height=380)
        d.plotly_chart(fig, use_container_width=True)

# ---------------- Tab 3: Model performance ----------------
with tab3:
    m1, m2, m3 = st.columns(3)
    for col, label, key in [(m1, "Train R²", "train_r2"), (m2, "Test R²", "test_r2"),
                            (m3, "Test MAE (Cr)", "mae")]:
        val = metrics.get(key)
        col.markdown(
            f'<div class="kpi"><small>{label}</small><h3>{val:.3f}</h3></div>' if val is not None
            else f'<div class="kpi"><small>{label}</small><h3>n/a</h3></div>',
            unsafe_allow_html=True,
        )
    st.write("")

    p, q = st.columns(2)
    if test_results is not None:
        lim = float(max(test_results["actual"].max(), test_results["predicted"].max()))
        fig = px.scatter(test_results, x="actual", y="predicted", opacity=0.7,
                         color_discrete_sequence=[PRIMARY], title="Actual vs predicted (test set)")
        fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", name="Perfect prediction",
                                 line=dict(color=ACCENT, dash="dash")))
        fig.update_layout(xaxis_title="Actual (Cr)", yaxis_title="Predicted (Cr)", height=420)
        p.plotly_chart(fig, use_container_width=True)

    if importance:
        imp = pd.Series(importance).sort_values().tail(12).reset_index()
        imp.columns = ["feature", "importance"]
        fig = px.bar(imp, x="importance", y="feature", orientation="h", color="importance",
                     color_continuous_scale="Sunset", title="What drives the price (permutation importance)")
        fig.update_layout(coloraxis_showscale=False, yaxis_title="", height=420)
        q.plotly_chart(fig, use_container_width=True)

    if metrics.get("train_r2") and metrics.get("test_r2") and metrics["train_r2"] - metrics["test_r2"] > 0.15:
        st.warning("The gap between train and test R² suggests overfitting, "
                   "so treat predictions as a rough guide.")