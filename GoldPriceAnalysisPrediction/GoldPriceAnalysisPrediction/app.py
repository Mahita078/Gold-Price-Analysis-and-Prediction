import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from model_utils import load_data, prepare_features, train_models, forecast_next_days, DATA_PATH

st.set_page_config(page_title="Aurum | Gold Price Analytics", page_icon="🟡", layout="wide")
st.markdown("""
<style>
.main {background:#f7f8fb}
.hero {padding:26px 30px;border-radius:18px;background:linear-gradient(110deg,#14213d,#334e75);color:white;margin-bottom:20px}
.hero h1 {color:white;margin:0;font-size:34px}.hero p{color:#e3eaf5;margin:8px 0 0}
.metric-card {background:white;padding:16px;border:1px solid #e7eaf0;border-radius:14px}
.small-muted{color:#697586;font-size:13px}
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🟡 AURUM — Gold Price Analytics</h1><p>Historical trend analysis, data mining and machine-learning based price forecasting</p></div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("Project controls")
    uploaded=st.file_uploader("Upload daily gold price CSV (optional)", type=["csv"])
    horizon=st.slider("Forecast horizon (days)", 7, 90, 30)
    st.caption("Expected columns: Date and Close (or Price). Optional: Open, High, Low, Volume.")
    st.divider()
    st.caption("Academic demonstration only. Forecasts are estimates, not investment advice.")

try:
    if uploaded:
        df=pd.read_csv(uploaded)
        df=load_data(df)
    else:
        df=load_data()
except Exception as e:
    st.error(f"Could not load dataset: {e}")
    st.stop()

features=prepare_features(df)
st.subheader("Dataset overview")
last=float(df["Close"].iloc[-1]); first=float(df["Close"].iloc[0])
change=(last/first-1)*100 if first else 0
c1,c2,c3,c4=st.columns(4)
c1.metric("Latest recorded close",f"${last:,.2f}")
c2.metric("Records",f"{len(df):,}")
c3.metric("Date range",f"{df.index.min().date()} → {df.index.max().date()}")
c4.metric("Overall change",f"{change:+.2f}%")

tab1,tab2,tab3,tab4=st.tabs(["📈 Trend analysis","🧪 Data mining","🤖 Prediction","📋 Dataset"])
with tab1:
    st.markdown("### Historical gold price")
    fig,ax=plt.subplots(figsize=(12,4)); ax.plot(df.index,df["Close"],linewidth=1.5);ax.set_ylabel("Closing price");ax.set_xlabel("Date");ax.grid(alpha=.25);fig.tight_layout();st.pyplot(fig);plt.close(fig)
    left,right=st.columns(2)
    with left:
        st.markdown("### Monthly average")
        monthly=df["Close"].resample("ME").mean()
        fig,ax=plt.subplots(figsize=(6,3));monthly.plot(ax=ax);ax.grid(alpha=.2);ax.set_ylabel("Average close");fig.tight_layout();st.pyplot(fig);plt.close(fig)
    with right:
        st.markdown("### Daily return distribution")
        returns=df["Close"].pct_change().dropna()*100
        fig,ax=plt.subplots(figsize=(6,3));ax.hist(returns,bins=35);ax.set_xlabel("Daily return (%)");ax.grid(alpha=.2);fig.tight_layout();st.pyplot(fig);plt.close(fig)
with tab2:
    st.markdown("### Descriptive statistics")
    st.dataframe(df[["Open","High","Low","Close"]].describe().T, use_container_width=True)
    st.markdown("### Correlation between numeric features")
    corr=features.select_dtypes(include="number").corr()
    fig,ax=plt.subplots(figsize=(8,5));im=ax.imshow(corr,cmap="coolwarm",vmin=-1,vmax=1);ax.set_xticks(range(len(corr.columns)),corr.columns,rotation=75,ha="right");ax.set_yticks(range(len(corr.columns)),corr.columns);fig.colorbar(im,ax=ax);fig.tight_layout();st.pyplot(fig);plt.close(fig)
    st.markdown("### Moving averages")
    fig,ax=plt.subplots(figsize=(12,4));ax.plot(df.index,df.Close,label="Close",alpha=.5);ax.plot(features.index,features.MA7,label="7-day MA");ax.plot(features.index,features.MA30,label="30-day MA");ax.legend();ax.grid(alpha=.2);fig.tight_layout();st.pyplot(fig);plt.close(fig)
with tab3:
    st.markdown("### Train and compare forecasting models")
    st.info("Models use a chronological train/test split. No random shuffling is used for time-series data.")
    if st.button("Train models and generate forecast",type="primary"):
        with st.spinner("Training baseline and machine-learning models..."):
            results,forecast_df,metrics=train_models(df,horizon)
        st.session_state["results"]=results
        st.session_state["forecast"]=forecast_df
        st.session_state["metrics"]=metrics
    if "metrics" in st.session_state:
        st.markdown("#### Test-set performance")
        st.dataframe(st.session_state["metrics"],use_container_width=True)
        st.caption("MAE and RMSE are calculated on the held-out latest portion of historical data. Lower is better.")
        st.markdown("#### Forecast")
        fdf=st.session_state["forecast"]
        fig,ax=plt.subplots(figsize=(12,4));ax.plot(df.tail(180).index,df.tail(180).Close,label="Historical");ax.plot(fdf.index,fdf["XGBoost forecast"],label="XGBoost forecast",marker="o",markersize=2);ax.plot(fdf.index,fdf["Naive baseline"],label="Naive baseline",linestyle="--");ax.legend();ax.grid(alpha=.2);fig.tight_layout();st.pyplot(fig);plt.close(fig)
        st.dataframe(fdf,use_container_width=True)
        st.download_button("Download forecast CSV",fdf.to_csv().encode("utf-8"),"gold_price_forecast.csv","text/csv")
    else:
        st.caption("Click the button to train models. The first run may take a few seconds.")
with tab4:
    st.dataframe(df.tail(500).reset_index(),use_container_width=True)
    st.download_button("Download cleaned dataset",df.to_csv().encode("utf-8"),"cleaned_gold_prices.csv","text/csv")

st.divider()
st.caption("DMT Project: Gold Price Analysis and Prediction | Python · Pandas · Scikit-learn · XGBoost · Streamlit")
