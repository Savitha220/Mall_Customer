import streamlit as st
import pandas as pd
import joblib
import requests
import time
from streamlit_lottie import st_lottie
import plotly.express as px

kmeans = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
cluster_labels = joblib.load("cluster_labels.pkl")


st.set_page_config(page_title="Mall Customer Segmentation", page_icon="🛍️", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #d1c4fc, #b39ddb);
        font-family: 'Poppins', sans-serif;
        color: #3d0066;
    }
    @keyframes textFade {
        0% {opacity:0; transform: translateY(-20px);}
        100% {opacity:1; transform: translateY(0);}
    }
    .animated-text {animation: textFade 1s ease-in-out;}

    /* Gradient moving text */
    .gradient-text {
        background: linear-gradient(270deg, #6a0dad, #8e44ad, #c3aed6, #d4b8f4);
        background-size: 800% 800%;
        -webkit-background-clip: text;
    }
    @keyframes gradientMove {
        0% {background-position: 0% 50%;}
        50% {background-position: 100% 50%;}
        100% {background-position: 0% 50%;}
    }

    /* Button styling */
    .stButton>button {
        background: linear-gradient(135deg, #6a0dad, #8e44ad);
        color: white;
        border-radius: 20px;
        padding: 12px 25px;
        font-size: 16px;
        font-weight: 600;
        transition: all 0.3s ease-in-out;
        border: none;
        box-shadow: 0 4px 12px rgba(0,0,0,0.2);
    }
    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0 6px 20px rgba(0,0,0,0.3);
    }

    /* Card styling */
    @keyframes fadeInUp {
        0% {opacity:0; transform: translateY(20px);}
        100% {opacity:1; transform: translateY(0);}
    }
    .card {
        background: rgba(255,255,255,0.15);
        backdrop-filter: blur(12px);
        padding: 25px;
        border-radius: 20px;
        text-align: center;
        margin: 20px 0;
        box-shadow: 0 8px 32px rgba(0,0,0,0.15);
        animation: fadeInUp 0.8s ease-in-out;
        transition: all 0.3s ease-in-out;
    }
    .card:hover {
        transform: translateY(-8px) scale(1.02);
        box-shadow: 0 12px 40px rgba(0,0,0,0.25);
    }
    .csv-card {
        background: rgba(255,255,255,0.1);
        backdrop-filter: blur(8px);
        padding: 15px;
        border-radius: 15px;
        margin: 10px 0;
        box-shadow: 0 4px 12px rgba(0,0,0,0.2);
        animation: fadeInUp 0.8s ease-in-out;
        transition: all 0.3s ease-in-out;
    }
    .csv-card:hover {
        transform: translateY(-5px);
    }

    /* Table Styling */
    .stDataFrame th {
        background-color: #8e44ad !important;
        color: white !important;
    }

    /* Tabs animation */
    [data-baseweb="tab-content"] {
        animation: fadeInUp 0.8s ease-in-out;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div style="text-align: center;">
        <h1 class='animated-text gradient-text'>🛍️ Mall Customer Segmentation</h1>
        <h4 class='animated-text'>Discover your customer types and improve your business ✨</h4>
        <h6 class='animated-text'>Please enter Annual Income in USD (k$). For example, $40k = 40💡</h6>
    </div>
    """,
    unsafe_allow_html=True
)

personas = {
    0: "🎯 Average Shoppers – Middle income & spending",
    1: "💎 Premium Shoppers – High income, high spenders",
    2: "💫 Shopping addicts – Low income, high spending",
    3: "📊 Conservative Customers – High income, low spenders",
    4: "🛍️ Budget Buyers – Low income, low spending"
}

gradients = {
    0: "linear-gradient(to right, #a18cd1, #fbc2eb)",
    1: "linear-gradient(to right, #c3aed6, #f5d0ff)",
    2: "linear-gradient(to right, #e0c3fc, #8ec5fc)",
    3: "linear-gradient(to right, #b19cd9, #fad0c4)",
    4: "linear-gradient(to right, #d4b8f4, #c2e9fb)"
}


tab1, tab2 = st.tabs(["🌐 Single Customer Input", "📂 Batch Prediction (CSV Upload)"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        income = st.number_input("💰 Annual Income (k$)", min_value=0, max_value=400, value=50, step=1)
    with col2:
        score = st.number_input("🛒 Spending Score (1-100)", min_value=1, max_value=100, value=50, step=1)

    if st.button("✨ Find My Segment"):
        with st.spinner("🔍 Analyzing customer data..."):
            time.sleep(1.5)

        input_data = pd.DataFrame([[income, score]], columns=['Annual Income (k$)', 'Spending Score (1-100)'])
        input_scaled = scaler.transform(input_data)
        cluster_id = int(kmeans.predict(input_scaled)[0])
        label = cluster_labels.get(cluster_id, f"Cluster {cluster_id}")

        st.markdown("---")
        st.markdown(
            f"<div class='card' style='background: {gradients[cluster_id]};'><h2>{label}</h2><p>{personas[cluster_id]}</p></div>",
            unsafe_allow_html=True
        )


with tab2:
    st.markdown("## Upload CSV for Multiple Customers")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.markdown("### 📑 Uploaded Data Preview")
        st.dataframe(df.head())

        st.markdown("### 🔧 Map your columns")
        income_col = st.selectbox("Select column for Annual Income", df.columns)
        score_col = st.selectbox("Select column for Spending Score", df.columns)

        if st.button("🚀 Run Batch Prediction"):
            try:
                with st.spinner("🔍 Running batch predictions..."):
                    time.sleep(2)

                df_renamed = df.rename(columns={income_col: "Annual Income (k$)", score_col: "Spending Score (1-100)"})
                X_scaled = scaler.transform(df_renamed[['Annual Income (k$)', 'Spending Score (1-100)']])
                df_renamed['Cluster_ID'] = kmeans.predict(X_scaled)
                df_renamed['Segment'] = df_renamed['Cluster_ID'].map(cluster_labels)

                st.session_state["predicted_df"] = df_renamed

                st.markdown("<div class='card'>✅ Batch Predictions Done!</div>", unsafe_allow_html=True)
                st.dataframe(df_renamed)

                st.download_button("📥 Download Predictions", df_renamed.to_csv(index=False), "predictions.csv", "text/csv")

            except Exception as e:
                st.error(f"❌ Error during prediction: {e}")

    if "predicted_df" in st.session_state:
        df_pred = st.session_state["predicted_df"]

        st.markdown("### 📊 Cluster Distribution")
        fig = px.histogram(
            df_pred,
            x="Segment",
            color="Segment",
            title="Customer Segment Distribution",
            template="plotly_dark",
            color_discrete_sequence=["#4b0082", "#5a0dad", "#6a1bd9", "#7b2cf0", "#8c3fff"],
            height=350
        )
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='white'
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### 🔍 View Customers by Segment")
        seg_cols = st.columns(len(cluster_labels))

        for idx, (cid, label) in enumerate(cluster_labels.items()):
            if seg_cols[idx].button(label):
                st.subheader(f"📌 Customers in {label}")
                st.markdown("<div class='csv-card'>", unsafe_allow_html=True)
                st.dataframe(df_pred[df_pred["Cluster_ID"] == cid])
                st.markdown("</div>", unsafe_allow_html=True)
