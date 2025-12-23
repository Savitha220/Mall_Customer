import streamlit as st
import pandas as pd
import joblib
import requests
from streamlit_lottie import st_lottie
import plotly.express as px

kmeans = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
cluster_labels = joblib.load("cluster_labels.pkl") 


animations = {
    0: "https://assets4.lottiefiles.com/packages/lf20_fclga8fl.json",
    1: "https://assets8.lottiefiles.com/packages/lf20_uxndzn0b.json",
    2: "https://assets10.lottiefiles.com/packages/lf20_q5pk6p1k.json",
    3: "https://assets9.lottiefiles.com/packages/lf20_y6ub1gvy.json",
    4: "https://assets5.lottiefiles.com/packages/lf20_joijc3bt.json"
}
celebration_url = "https://assets1.lottiefiles.com/packages/lf20_jbrw3hcz.json"

def load_lottie(url: str):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

st.set_page_config(page_title="Mall Customer Segmentation", page_icon="🛍️", layout="wide")

st.markdown(
    """
    <style>
    .stApp {background: linear-gradient(135deg, #d1c4fc, #b39ddb); font-family: 'Poppins', sans-serif; color: #3d0066;}
    @keyframes textFade {0% {opacity:0; transform: translateY(-20px);} 100% {opacity:1; transform: translateY(0);}}
    .animated-text {animation: textFade 1s ease-in-out;}
    .stButton>button {background: linear-gradient(135deg, #6a0dad, #8e44ad); color: white; border-radius: 20px; padding: 12px 25px; font-size: 16px; font-weight: 600; transition: all 0.3s ease-in-out; border: none; box-shadow: 0 4px 12px rgba(0,0,0,0.2);}
    .stButton>button:hover {transform: scale(1.05); box-shadow: 0 6px 20px rgba(0,0,0,0.3);}
    .stAlert > div:first-child { display: none; }
    @keyframes fadeInUp {0% {opacity:0; transform: translateY(20px);} 100% {opacity:1; transform: translateY(0);}
    }
    .card {background: rgba(255,255,255,0.15); backdrop-filter: blur(12px); padding: 25px; border-radius: 20px; text-align: center; margin: 20px 0; box-shadow: 0 8px 32px rgba(0,0,0,0.15); animation: fadeInUp 0.8s ease-in-out; transition: all 0.3s ease-in-out;}
    .csv-card {background: rgba(255,255,255,0.1); backdrop-filter: blur(8px); padding: 15px; border-radius: 15px; margin: 10px 0; box-shadow: 0 4px 12px rgba(0,0,0,0.2); animation: fadeInUp 0.8s ease-in-out;}
    .col-animate {animation: fadeInUp 1s ease-in-out;}
    .stDataFrame th {background-color: #8e44ad !important; color: white !important;}
    .stTabs [role="tab"] {transition: all 0.5s ease-in-out;}
    .stTabs [role="tab"]:hover {transform: scale(1.05); color: #6a0dad !important;}
    </style>
    """, unsafe_allow_html=True
)

st.markdown(
    """
    <div style="text-align: center;">
        <h1 class='animated-text'>🛍️ Mall Customer Segmentation</h1>
        <h4 class='animated-text'>Discover your customer types and improve your business ✨</h4>
        <h6 class='animated-text'>Please enter Annual Income in USD (k$). For example, $40k = 40💡</h6>
    </div>
    """,
    unsafe_allow_html=True
)


tab1, tab2 = st.tabs(["🌐 Single Customer Input", "📂 Batch Prediction (CSV Upload)"])


with tab1:
    col1, col2 = st.columns(2)
    with col1:
        income = st.number_input("💰 Annual Income (k$)", min_value=0, max_value=200, value=50, step=1)
    with col2:
        score = st.number_input("🛒 Spending Score (1-100)", min_value=1, max_value=100, value=50, step=1)

    if st.button("✨ Find My Segment"):
        input_data = pd.DataFrame([[income, score]], columns=['Annual Income (k$)', 'Spending Score (1-100)'])
        input_scaled = scaler.transform(input_data)
        cluster_id = int(kmeans.predict(input_scaled)[0])
        label = cluster_labels.get(cluster_id, f"Cluster {cluster_id}")

        colors = {0:"#a18cd1", 1:"#c3aed6", 2:"#e0c3fc", 3:"#b19cd9", 4:"#d4b8f4"}
        color = colors.get(cluster_id, "#ffffff")

        st.markdown("---")
        st.markdown(
            f"<div class='card col-animate' style='background: linear-gradient(to right, {color}, rgba(255,255,255,0.1));'><h2>{label}</h2></div>",
            unsafe_allow_html=True
        )

    
        lottie_json = load_lottie(animations.get(cluster_id, ""))
        if lottie_json:
            st_lottie(lottie_json, height=250, key=str(cluster_id))

    
        celebration = load_lottie(celebration_url)
        if celebration:
            st_lottie(celebration, height=180, key="celebration")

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
                df_renamed = df.rename(columns={income_col: "Annual Income (k$)", score_col: "Spending Score (1-100)"})
                X_scaled = scaler.transform(df_renamed[['Annual Income (k$)', 'Spending Score (1-100)']])
                df_renamed['Cluster_ID'] = kmeans.predict(X_scaled)
                df_renamed['Segment'] = df_renamed['Cluster_ID'].map(cluster_labels)

                
                st.session_state["predicted_df"] = df_renamed

                st.markdown("<div class='card col-animate'>Batch Predictions Done!</div>", unsafe_allow_html=True)
                st.dataframe(df_renamed)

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
                st.markdown("<div class='csv-card col-animate'>", unsafe_allow_html=True)
                st.dataframe(df_pred[df_pred["Cluster_ID"] == cid])
                st.markdown("</div>", unsafe_allow_html=True)
