import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from tensorflow import keras

st.set_page_config(
    page_title="Retail Rating Bench",
    page_icon="▣",
    layout="wide",
)

ARTIFACT_DIR = Path("artifacts")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Space+Grotesk:wght@400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Space Grotesk', sans-serif;
    }
    .stApp {
        background-color: #0b0e14;
        color: #e2e8f0;
    }
    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 2.5rem;
        max-width: 1240px;
    }
    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        border-bottom: 1px solid #222a38;
        padding-bottom: 14px;
        margin-bottom: 18px;
        gap: 16px;
        flex-wrap: wrap;
    }
    .topbar h1 {
        margin: 0;
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #f8fafc;
    }
    .topbar p {
        margin: 4px 0 0 0;
        font-size: 0.88rem;
        color: #8b9bb4;
    }
    .specs {
        display: flex;
        gap: 18px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        color: #94a3b8;
    }
    .specs span b {
        color: #f8fafc;
        font-weight: 600;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #101520;
        border: 1px solid #202938 !important;
        border-radius: 6px !important;
        padding: 4px 8px;
    }
    .kicker {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #8b9bb4;
        margin-bottom: 4px;
    }
    .score-xgb {
        font-family: 'JetBrains Mono', monospace;
        font-size: 2.15rem;
        font-weight: 700;
        color: #f59e0b;
        line-height: 1.05;
    }
    .score-fnn {
        font-family: 'JetBrains Mono', monospace;
        font-size: 2.15rem;
        font-weight: 700;
        color: #14b8a6;
        line-height: 1.05;
    }
    .delta-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-top: 1px solid #1e2636;
        margin-top: 14px;
        padding-top: 10px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        color: #94a3b8;
    }
    .badge-best {
        color: #f8fafc;
        background: #1a2232;
        border: 1px solid #2d3a52;
        padding: 2px 8px;
        border-radius: 4px;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"] {
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 600;
        font-size: 0.88rem;
        color: #8b9bb4;
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        color: #f8fafc !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    prep = joblib.load(ARTIFACT_DIR / "preprocessor.joblib")
    xgb_model = joblib.load(ARTIFACT_DIR / "xgboost_model.joblib")
    fnn_model = keras.models.load_model(ARTIFACT_DIR / "fnn_model.keras")
    meta = {}
    meta_path = ARTIFACT_DIR / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return prep, xgb_model, fnn_model, meta


def classify_sentiment(score: float) -> str:
    if score >= 4.2:
        return "Sangat Puas"
    if score >= 3.2:
        return "Cukup Puas"
    return "Perlu Perbaikan"


def clean_feature_name(raw: str) -> str:
    return (
        raw.replace("num__", "")
        .replace("cat__", "")
        .replace("Product_Category_", "Cat: ")
        .replace("Payment_Method_", "Pay: ")
        .replace("Location_", "Loc: ")
        .replace("Gender_", "Gen: ")
    )


required = [
    ARTIFACT_DIR / "preprocessor.joblib",
    ARTIFACT_DIR / "xgboost_model.joblib",
    ARTIFACT_DIR / "fnn_model.keras",
]
if not all(p.exists() for p in required):
    st.warning("Artefak model belum ditemukan. Jalankan `python train.py` terlebih dahulu.")
    st.stop()

prep, xgb_model, fnn_model, meta = load_artifacts()
best_model = meta.get("best_model", "-")

st.markdown(
    f"""
    <div class="topbar">
        <div>
            <h1>Prediksi Kepuasan Pelanggan</h1>
            <p>Transaksi Ritel Global &mdash; Feedforward Neural Network vs. XGBoost</p>
        </div>
        <div class="specs">
            <span>ROWS <b>50,000</b></span>
            <span>SCALE <b>1.0–5.0</b></span>
            <span>BEST <b>{best_model}</b></span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

PRESETS = {
    "Standar (Default)": dict(
        age=30, gender="Male", location="United States", category="Electronics",
        payment="Credit Card", unit_price=150.0, quantity=2, discount=15.0,
        delivery_days=5, month=6, day_of_week=2,
    ),
    "Pengiriman Cepat": dict(
        age=27, gender="Female", location="United Kingdom", category="Beauty",
        payment="PayPal", unit_price=65.0, quantity=1, discount=5.0,
        delivery_days=2, month=11, day_of_week=4,
    ),
    "Order Besar / Diskon": dict(
        age=42, gender="Male", location="Germany", category="Home & Kitchen",
        payment="Bank Transfer", unit_price=240.0, quantity=4, discount=45.0,
        delivery_days=12, month=12, day_of_week=5,
    ),
}

tab_pred, tab_eval, tab_xai = st.tabs(
    ["Prediksi Real-Time", "Perbandingan Model", "XAI & Insights"]
)

with tab_pred:
    preset_name = st.selectbox("Preset Skenario Uji", list(PRESETS.keys()))
    preset = PRESETS[preset_name]

    col_in, col_out = st.columns([1.25, 0.95], gap="medium")

    with col_in:
        with st.container(border=True):
            st.markdown('<div class="kicker">Parameter Transaksi</div>', unsafe_allow_html=True)
            mode = st.radio(
                "Mode Model",
                ["Bandingkan Keduanya", "XGBoost", "Feedforward NN"],
                horizontal=True,
            )

            c1, c2 = st.columns(2)
            with c1:
                age = st.slider("Customer Age", 18, 80, preset["age"])
                gender = st.selectbox(
                    "Gender", ["Male", "Female", "Other"],
                    index=["Male", "Female", "Other"].index(preset["gender"]),
                )
                location = st.text_input("Location", value=preset["location"])
                category = st.selectbox(
                    "Product Category",
                    ["Electronics", "Apparel", "Home & Kitchen", "Sports", "Beauty"],
                    index=["Electronics", "Apparel", "Home & Kitchen", "Sports", "Beauty"].index(preset["category"]),
                )
                payment = st.selectbox(
                    "Payment Method",
                    ["Credit Card", "PayPal", "Bank Transfer", "Crypto"],
                    index=["Credit Card", "PayPal", "Bank Transfer", "Crypto"].index(preset["payment"]),
                )
                month = st.slider("Month", 1, 12, preset["month"])

            with c2:
                unit_price = st.number_input("Unit Price", min_value=0.0, value=float(preset["unit_price"]), step=5.0)
                quantity = st.number_input("Quantity", min_value=1, value=int(preset["quantity"]), step=1)
                discount = st.number_input("Discount Applied", min_value=0.0, value=float(preset["discount"]), step=1.0)
                revenue = float(max(0.0, unit_price * quantity - discount))
                st.number_input("Total Revenue (otomatis)", min_value=0.0, value=revenue, disabled=True)
                delivery_days = st.slider("Delivery Time (Days)", 1, 30, preset["delivery_days"])
                day_of_week = st.slider("Day of Week (0=Sen, 6=Min)", 0, 6, preset["day_of_week"])

            predict_btn = st.button("Jalankan Prediksi", type="primary", use_container_width=True)

    with col_out:
        with st.container(border=True):
            st.markdown('<div class="kicker">Output Inferensi</div>', unsafe_allow_html=True)

            if predict_btn:
                row = pd.DataFrame(
                    [
                        {
                            "Customer_Age": age,
                            "Unit_Price": unit_price,
                            "Quantity": quantity,
                            "Discount_Applied": discount,
                            "Total_Revenue": revenue,
                            "Delivery_Time_Days": delivery_days,
                            "Month": month,
                            "DayOfWeek": day_of_week,
                            "Gender": gender,
                            "Location": location,
                            "Product_Category": category,
                            "Payment_Method": payment,
                        }
                    ]
                )
                X_proc = prep.transform(row)
                raw_xgb = float(xgb_model.predict(X_proc)[0])
                raw_fnn = float(fnn_model.predict(X_proc, verbose=0)[0][0])

                pred_xgb = min(5.0, max(1.0, raw_xgb))
                pred_fnn = min(5.0, max(1.0, raw_fnn))

                if mode == "Bandingkan Keduanya":
                    r1, r2 = st.columns(2)
                    with r1:
                        st.markdown('<div class="kicker">XGBoost</div>', unsafe_allow_html=True)
                        st.markdown(f'<div class="score-xgb">{pred_xgb:.2f}</div>', unsafe_allow_html=True)
                        st.caption(classify_sentiment(pred_xgb))
                    with r2:
                        st.markdown('<div class="kicker">Feedforward NN</div>', unsafe_allow_html=True)
                        st.markdown(f'<div class="score-fnn">{pred_fnn:.2f}</div>', unsafe_allow_html=True)
                        st.caption(classify_sentiment(pred_fnn))
                    avg_score = (pred_xgb + pred_fnn) / 2
                    spread = abs(pred_xgb - pred_fnn)
                    spread_text = f"Δ {spread:.2f}"
                elif mode == "XGBoost":
                    st.markdown('<div class="kicker">XGBoost</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="score-xgb">{pred_xgb:.2f} / 5.0</div>', unsafe_allow_html=True)
                    st.caption(classify_sentiment(pred_xgb))
                    avg_score = pred_xgb
                    spread_text = "single model"
                else:
                    st.markdown('<div class="kicker">Feedforward NN</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="score-fnn">{pred_fnn:.2f} / 5.0</div>', unsafe_allow_html=True)
                    st.caption(classify_sentiment(pred_fnn))
                    avg_score = pred_fnn
                    spread_text = "single model"

                st.progress(min(1.0, max(0.0, (avg_score - 1.0) / 4.0)))
                st.markdown(
                    f"""
                    <div class="delta-row">
                        <span>{spread_text}</span>
                        <span class="badge-best">BEST: {best_model}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.info("Pilih preset atau atur parameter di kiri, lalu klik **Jalankan Prediksi**.")

with tab_eval:
    metrics_path = ARTIFACT_DIR / "metrics_comparison.csv"
    scatter_path = ARTIFACT_DIR / "actual_vs_pred.png"

    with st.container(border=True):
        st.markdown('<div class="kicker">Evaluasi Test Set</div>', unsafe_allow_html=True)
        if metrics_path.exists():
            mdf = pd.read_csv(metrics_path)
            st.dataframe(mdf, use_container_width=True, hide_index=True)
        else:
            st.info("File `metrics_comparison.csv` belum tersedia.")

    if scatter_path.exists():
        with st.container(border=True):
            st.markdown('<div class="kicker">Actual vs. Predicted</div>', unsafe_allow_html=True)
            st.image(str(scatter_path), use_container_width=True)

with tab_xai:
    xai_path = ARTIFACT_DIR / "xai_permutation_xgb.csv"
    with st.container(border=True):
        st.markdown('<div class="kicker">Permutation Feature Importance (XGBoost)</div>', unsafe_allow_html=True)
        if xai_path.exists():
            fi_df = pd.read_csv(xai_path).copy()
            fi_df["feature_clean"] = fi_df["feature"].map(clean_feature_name)
            fi_sorted = fi_df.sort_values("importance_rmse", ascending=True).tail(10)

            plt.style.use("dark_background")
            fig, ax = plt.subplots(figsize=(8.5, 4.2))
            fig.patch.set_facecolor("#101520")
            ax.set_facecolor("#101520")
            ax.barh(fi_sorted["feature_clean"], fi_sorted["importance_rmse"], color="#f59e0b", height=0.62)
            ax.set_xlabel("RMSE Increase on Permutation", color="#94a3b8", fontsize=9)
            ax.tick_params(colors="#cbd5e1", labelsize=8.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#273244")
            ax.spines["bottom"].set_color("#273244")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            st.dataframe(
                fi_df[["feature_clean", "importance_rmse"]].rename(
                    columns={"feature_clean": "feature"}
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("File `xai_permutation_xgb.csv` belum tersedia.")